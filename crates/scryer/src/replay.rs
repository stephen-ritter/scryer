//! Play back a recorded scene file: render a Basilisk flight offline.
//!
//! A recording holds the same messages the live wire carries, so playback feeds
//! them to the same handler the socket feeds them to — the same decode, the same
//! scene assembly, the same renderer. What differs is only where the bytes come
//! from and that nobody is waiting in lockstep:
//!
//! ```text
//! scryer --replay flight.bin --camera 1 --at 12.5 --out-dir frames
//! ```
//!
//! Two jobs live here. [`describe`] reports what a recording contains — records
//! kept and refused, the cameras it carries, whose state it holds, the time span —
//! which needs no renderer at all. [`play`] renders: it walks the recording,
//! applies every record to the scene, and answers an image request at the chosen
//! instants, writing each frame as `<camera>-<sim seconds>.png`. That name is the
//! one Basilisk's own camera module gives frames, with the camera id in front so
//! two eyes cannot collide.
//!
//! Requests are literal. A time past the end of the recording, or a camera the
//! recording never carried, is an error the process exits non-zero with; nothing
//! is silently substituted for what was asked for.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context};
use scene_core::scene::{Epoch, SceneStore};
use tracing::info;
use viz_wire::recording::{ReadError, Recording, Stats, Tick};
use viz_wire::{pb, Reply, Request, VizHandler};

use crate::App;

/// What to play back, and when.
#[derive(Debug, Clone)]
pub struct Plan {
    /// The recording to read.
    pub source: PathBuf,
    /// Where frames go.
    pub out_dir: PathBuf,
    /// Camera to render, or `None` for the first the recording carries.
    pub camera: Option<i64>,
    /// Sim times to render [s], in the order given.
    pub times: Vec<f64>,
    /// Render every Nth readable record instead of, or beside, `times`.
    pub every: Option<u64>,
    /// The date and time the flight started, for a recording that lost its own.
    /// Basilisk attaches the epoch only while it is fresh, so it reaches a file on
    /// the first messages alone (see `Epoch::from_pb`); a recording whose opening
    /// was damaged therefore carries no sun direction, which `--list` reports as
    /// `epoch: none`.
    /// A recording that lost its epoch for the reason above keeps its own if any
    /// record carries one: the file outvotes the flag.
    pub epoch: Option<Epoch>,
}

impl Plan {
    /// Check the request before touching the renderer: an output directory that
    /// cannot be made, or a cadence of zero, should fail here rather than after a
    /// minute of reading.
    fn validate(&self) -> anyhow::Result<()> {
        ensure!(self.every != Some(0), "--every counts records, so it must be at least 1");
        std::fs::create_dir_all(&self.out_dir)
            .with_context(|| format!("creating the output directory {}", self.out_dir.display()))?;
        Ok(())
    }
}

/// Read a date and optional time as the run epoch: `2026-12-10`, or
/// `2026-12-10T14:30`, or `2026-12-10T14:30:05.5`. A trailing `Z` is accepted
/// and ignored — the wire carries no zone either, and Basilisk's own epoch is
/// UTC by convention.
///
/// Calendar depth stops at the ranges a clock can show (month `1..=12`, day
/// `1..=31`, hour `..=23`, minute and second `< 60`). Which months have 30 days
/// is left to the sun's own arithmetic: `2026-02-30` names a real instant one
/// day after the 28th, which is what a reader of a start time would expect, and
/// a day the calendar lacks is not the reason a frame would come out wrong.
pub fn parse_epoch(text: &str) -> anyhow::Result<Epoch> {
    let trimmed = text.trim().strip_suffix('Z').unwrap_or(text).trim();
    let (date, clock) = match trimmed.split_once(['T', ' ']) {
        Some((date, clock)) => (date, clock),
        None => (trimmed, ""),
    };
    let mut epoch = Epoch { year: 0, month: 1, day: 1, hours: 0, minutes: 0, seconds: 0.0 };
    let mut date_fields = date.split('-');
    let (year, month, day) = match (date_fields.next(), date_fields.next(), date_fields.next()) {
        (Some(y), Some(m), Some(d)) if date_fields.next().is_none() => (y, m, d),
        _ => bail!("{text:?} does not start with a date like 2026-12-10"),
    };
    epoch.year = number(year, "year", i32::MIN, i32::MAX)?;
    epoch.month = number(month, "month", 1, 12)?;
    epoch.day = number(day, "day", 1, 31)?;

    if clock.is_empty() {
        return Ok(epoch);
    }
    let mut fields = clock.split(':');
    let (hours, minutes, seconds) = match (fields.next(), fields.next(), fields.next()) {
        (Some(h), Some(mi), Some(s)) if fields.next().is_none() => (h, mi, s),
        (Some(h), Some(mi), None) if fields.next().is_none() => (h, mi, "0"),
        _ => bail!("{text:?} has a time that is neither HH:MM nor HH:MM:SS"),
    };
    epoch.hours = number(hours, "hour", 0, 23)?;
    epoch.minutes = number(minutes, "minute", 0, 59)?;
    let seconds: f64 =
        seconds.parse().with_context(|| format!("{seconds:?} is not a number of seconds"))?;
    ensure!(
        (0.0..60.0).contains(&seconds),
        format!("second {seconds} in {text:?} is outside 0..60")
    );
    epoch.seconds = seconds;
    Ok(epoch)
}

/// One whole-number field of a date or time, with the message naming which one.
fn number(text: &str, name: &str, low: i32, high: i32) -> anyhow::Result<i32> {
    let value: i32 = text.parse().with_context(|| format!("{text:?} is not a whole {name}"))?;
    ensure!((low..=high).contains(&value), format!("{name} {value} is outside {low}..={high}"));
    Ok(value)
}

/// Write an epoch back the way [`parse_epoch`] reads it, for reports.
fn format_epoch(epoch: &Epoch) -> String {
    if epoch.hours == 0 && epoch.minutes == 0 && epoch.seconds == 0.0 {
        return format!("{:04}-{:02}-{:02}", epoch.year, epoch.month, epoch.day);
    }
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:06.3}",
        epoch.year, epoch.month, epoch.day, epoch.hours, epoch.minutes, epoch.seconds
    )
}

/// A message carrying nothing but the epoch, so a named start time reaches the
/// scene through the same apply path a live world's first message does.
fn epoch_tick(epoch: &Epoch) -> pb::VizMessage {
    pb::VizMessage {
        epoch: Some(pb::viz_message::EpochDateTime {
            year: epoch.year,
            month: epoch.month,
            day: epoch.day,
            hours: epoch.hours,
            minutes: epoch.minutes,
            seconds: epoch.seconds,
        }),
        ..Default::default()
    }
}

/// What a recording holds. Built while reading, printed as-is.
#[derive(Debug, Default)]
struct Inventory {
    /// First and last sim time seen [s].
    first_s: Option<f64>,
    last_s: Option<f64>,
    /// Camera ids the recording configured.
    cameras: BTreeSet<i64>,
    /// Parent body names of those cameras.
    camera_parents: Vec<String>,
    /// Image size the first camera asked for.
    resolution: Option<[i64; 2]>,
    /// Sky selector of the first camera.
    skybox: String,
    /// Craft names carrying state.
    spacecraft: BTreeSet<String>,
    /// Celestial bodies the world reported.
    bodies: BTreeSet<String>,
    /// The run epoch, if any record carried one. Basilisk sends it once, at the
    /// start, so a recording whose opening was damaged arrives without it - and
    /// without it no renderer can place the sun.
    epoch: Option<Epoch>,
}

impl Inventory {
    /// Note one record's content.
    fn absorb(&mut self, tick: &Tick) {
        let at = tick.sim_seconds();
        if self.first_s.is_none() {
            self.first_s = Some(at);
        }
        self.last_s = Some(at);
        for camera in &tick.message.cameras {
            self.cameras.insert(camera.camera_id);
            let parent = camera.parent_name.clone();
            if !parent.is_empty() && !self.camera_parents.contains(&parent) {
                self.camera_parents.push(parent);
            }
            if self.resolution.is_none() && camera.resolution.len() == 2 {
                let width = camera.resolution[0];
                let height = camera.resolution[1];
                self.resolution = Some([width, height]);
            }
            if self.skybox.is_empty() {
                self.skybox.clone_from(&camera.skybox);
            }
        }
        for craft in &tick.message.spacecraft {
            if !craft.spacecraft_name.is_empty() {
                self.spacecraft.insert(craft.spacecraft_name.clone());
            }
        }
        for body in &tick.message.celestial_bodies {
            if !body.body_name.is_empty() {
                self.bodies.insert(body.body_name.clone());
            }
        }
        if self.epoch.is_none() {
            self.epoch = tick.message.epoch.as_ref().map(Epoch::from_pb);
        }
    }

    /// Print the report. Machine-readable lines: the tests read these.
    fn print(&self, stats: &Stats, source: &Path, faults: &[String]) {
        let span = match (self.first_s, self.last_s) {
            (Some(first), Some(last)) => format!("{first:.6} .. {last:.6} s"),
            _ => "none".into(),
        };
        let resolution = self.resolution.map_or_else(|| "none".into(), |[w, h]| format!("{w}x{h}"));
        println!("recording: {}", source.display());
        println!("records: {} kept, {} refused", stats.kept, stats.refused());
        println!("sim time: {span}");
        println!(
            "cameras: {}",
            if self.cameras.is_empty() {
                "none".into()
            } else {
                self.cameras.iter().map(i64::to_string).collect::<Vec<_>>().join(", ")
            }
        );
        println!("camera parents: {}", join_or_none(&self.camera_parents));
        println!("camera resolution: {resolution}");
        println!("camera sky: {}", join_or_none(std::slice::from_ref(&self.skybox)));
        println!("spacecraft: {}", join_or_none(&sorted(&self.spacecraft)));
        println!("bodies: {}", join_or_none(&sorted(&self.bodies)));
        // Said plainly, because the consequence is a frame nobody recognises: with
        // no epoch and no sun body, lighting falls back to a fixed direction and
        // the planet can come out facing its own night side.
        println!(
            "epoch: {}",
            self.epoch.as_ref().map_or_else(
                || "none (the sun has no direction: pass --epoch)".into(),
                format_epoch
            )
        );
        for fault in faults {
            println!("refused: {fault}");
        }
        // What is printed is a sample. A file damaged at every render-rate tick -
        // the shape Basilisk 2.12.2 leaves when a camera runs headless - faults
        // hundreds of times the same way, and the list would swallow the report.
        // Saying how many are held back keeps five from being read as all.
        let held_back = stats.refused().saturating_sub(faults.len() as u64);
        if held_back > 0 {
            println!("refused: {held_back} more, counted in the record line and not listed");
        }
    }
}

/// How many refused records a report names before counting the rest. A damaged
/// file repeats one fault for every tick of damage, so the first few carry the
/// information and the remainder only fill the screen. The total is always
/// printed, and so is how many were held back.
const FAULT_SAMPLE: usize = 5;

/// Report what a recording holds, rendering nothing.
///
/// # Errors
///
/// If the file cannot be opened, or holds no readable scene message at all.
pub fn describe(source: &Path) -> anyhow::Result<()> {
    let mut recording =
        Recording::open(source).with_context(|| format!("opening {}", source.display()))?;
    let mut inventory = Inventory::default();
    let mut faults: Vec<String> = Vec::new();
    for item in &mut recording {
        match item {
            Ok(tick) => inventory.absorb(&tick),
            Err(ReadError::Fault(fault)) => {
                if faults.len() < FAULT_SAMPLE {
                    faults.push(fault.to_string());
                }
            }
            Err(ReadError::Io(err)) => {
                return Err(err).with_context(|| format!("reading {}", source.display()));
            }
        }
    }
    let stats = recording.stats();
    ensure!(stats.kept > 0, "{} holds no readable scene message: {stats}", source.display());
    inventory.print(&stats, source, &faults);
    Ok(())
}

/// A whole recording, held in memory, so a window may show any instant of it.
///
/// [`play`] streams: it never needs more than the record in hand, because the
/// file runs forward and nobody is watching it arrive. A window is the opposite —
/// a dragged slider goes anywhere in the flight — so the readable records are
/// kept in order and seeking replays from the start up to the chosen one. That
/// is cheap next to a render, and it means the window reaches an instant through
/// exactly the records a forward pass would, in the same order, instead of
/// through a second path that built a scene out of one record alone.
#[derive(Debug)]
pub struct Steps {
    /// The readable records, in file order, epoch message first if one was
    /// named and the file carried none of its own.
    messages: Vec<pb::VizMessage>,
    /// Sim time of each record [s], parallel to `messages`.
    times: Vec<f64>,
    /// Records the reader refused.
    faults: u64,
}

impl Steps {
    /// How many instants the window may choose from.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.messages.len()
    }

    /// Whether the recording held nothing readable at all.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.messages.is_empty()
    }

    /// Records the reader refused, so a panel can say the flight has holes.
    #[must_use]
    pub const fn faults(&self) -> u64 {
        self.faults
    }

    /// Sim time of record `index`.
    #[must_use]
    pub fn time(&self, index: usize) -> Option<f64> {
        self.times.get(index).copied()
    }

    /// Bring `store` to the instant of record `index`.
    ///
    /// The store is rebuilt rather than nudged: applying records `0..=index` to
    /// an empty scene is what a forward pass would have left, and reusing the
    /// store that a later seek filled would leave state from an instant the
    /// operator has since moved away from.
    pub fn seek(&self, index: usize, store: &mut SceneStore) {
        let fresh = self.len().min(index.saturating_add(1));
        *store = SceneStore::new();
        for message in &self.messages[..fresh] {
            store.apply(message);
        }
    }
}

/// Read a recording once, for a window rather than a batch of files.
///
/// `epoch` is the start time named on the command line, for a recording whose
/// opening — and therefore its epoch block — was lost. As in [`play`], a file
/// that carries its own epoch keeps it.
///
/// # Errors
///
/// If the file cannot be opened or read, or holds no readable scene message.
pub fn load(source: &Path, epoch: Option<&Epoch>) -> anyhow::Result<Steps> {
    let mut recording =
        Recording::open(source).with_context(|| format!("opening {}", source.display()))?;
    let mut messages = Vec::new();
    let mut times = Vec::new();
    let mut faults = 0_u64;
    for item in &mut recording {
        match item {
            Ok(tick) => {
                times.push(tick.sim_seconds());
                messages.push(*tick.message);
            }
            Err(ReadError::Fault(err)) => {
                faults += 1;
                tracing::debug!(%err, "skipping an unreadable record");
            }
            Err(ReadError::Io(err)) => {
                return Err(err).with_context(|| format!("reading {}", source.display()));
            }
        }
    }
    ensure!(
        !messages.is_empty(),
        "{} holds no readable scene message: {}",
        source.display(),
        recording.stats()
    );
    let carried = messages.iter().any(|message| message.epoch.is_some());
    if let Some(epoch) = epoch.filter(|_| !carried) {
        // Told through the same apply path as any other message, so a window
        // gains its sun direction exactly the way a live world gives it.
        messages.insert(0, epoch_tick(epoch));
        times.insert(0, 0.0);
    }
    Ok(Steps { messages, times, faults })
}

/// Play a recording through the running renderer.
///
/// # Errors
///
/// If the recording cannot be read, carries no camera, or cannot answer one of
/// the requested instants. Frames written before such a refusal stay on disk.
pub fn play(app: &App, plan: &Plan) -> anyhow::Result<()> {
    plan.validate()?;
    if let Some(epoch) = &plan.epoch {
        // Told through the scene's own apply path, as a first message would be, so
        // playback gains the start time exactly the way a live world does. A record
        // carrying its own epoch still wins - the file knows better than a guess
        // made on the command line.
        ensure!(
            matches!(app.handle(Request::SimUpdate(Box::new(epoch_tick(epoch)))), Reply::Ok),
            "the renderer refused the named epoch {epoch:?}"
        );
        info!(epoch = %format_epoch(epoch), "giving the scene the epoch named on the command line");
    }
    let mut recording = Recording::open(&plan.source)
        .with_context(|| format!("opening {}", plan.source.display()))?;
    let mut inventory = Inventory::default();
    // Requested times still owed, smallest first: the recording runs forward, so
    // the earliest open request is answered by the first record at or after it.
    let mut owed: Vec<f64> = {
        let mut times = plan.times.clone();
        times.sort_by(f64::total_cmp);
        times
    };
    let mut written = 0usize;
    let mut seen = 0u64;
    // The last record applied, so a request-less run can render the final state.
    let mut last: Option<f64> = None;
    let mut refused: Vec<String> = Vec::new();
    for item in &mut recording {
        let tick = match item {
            Ok(tick) => tick,
            Err(ReadError::Fault(fault)) => {
                if refused.len() < FAULT_SAMPLE {
                    refused.push(fault.to_string());
                }
                continue;
            }
            Err(ReadError::Io(err)) => {
                return Err(err).with_context(|| format!("reading {}", plan.source.display()));
            }
        };
        inventory.absorb(&tick);
        let at = tick.sim_seconds();
        // The scene the handler will render must be this instant, so the record
        // goes to the renderer before any frame is asked for.
        if !matches!(app.handle(Request::SimUpdate(tick.message)), Reply::Ok) {
            bail!(
                "the renderer refused the record at {at:.6} s; it is out of memory, out of a \
                 device, or gone"
            );
        }
        // Every open request this record has reached is answered from it.
        while owed.first().is_some_and(|requested| *requested <= at) {
            let requested = owed.remove(0);
            write_frame(app, plan, &inventory, requested)?;
            written += 1;
        }
        if plan.every.is_some_and(|n| seen.is_multiple_of(n)) {
            write_frame(app, plan, &inventory, at)?;
            written += 1;
        }
        seen += 1;
        last = Some(at);
    }
    let stats = recording.stats();
    for fault in &refused {
        info!("recording refused a record: {fault}");
    }
    let held_back = stats.refused().saturating_sub(refused.len() as u64);
    if held_back > 0 {
        info!("recording refused {held_back} more records than the {FAULT_SAMPLE} listed");
    }
    ensure!(stats.kept > 0, "{} holds no readable scene message: {stats}", plan.source.display());
    // Nothing asked for: one frame of the last state, so `--replay` alone is
    // useful and never renders thousands of images by accident.
    if plan.times.is_empty() && plan.every.is_none() {
        if let Some(at) = last {
            write_frame(app, plan, &inventory, at)?;
            written += 1;
        }
    }
    if !owed.is_empty() {
        let unanswered: Vec<String> = owed.iter().map(|t| format!("{t:.6} s")).collect();
        bail!(
            "{} of {} requested times are past the end of the recording ({}); wrote {written} \
             frame(s) to {}",
            owed.len(),
            plan.times.len(),
            unanswered.join(", "),
            plan.out_dir.display(),
        );
    }
    println!(
        "played {} records ({} refused), wrote {written} frame(s) to {}",
        stats.kept,
        stats.refused(),
        plan.out_dir.display()
    );
    Ok(())
}

/// Render one instant and write it. The camera, when the caller did not name one,
/// is the first the recording configured — which is why the inventory is passed
/// in rather than resolved ahead of time.
fn write_frame(
    app: &App,
    plan: &Plan,
    inventory: &Inventory,
    requested_s: f64,
) -> anyhow::Result<()> {
    let Some(camera) = plan.camera.or_else(|| inventory.cameras.iter().next().copied()) else {
        bail!(
            "the recording configures no camera, so nothing can be rendered; pass --camera with \
             an id the world sent"
        );
    };
    if !inventory.cameras.is_empty() && !inventory.cameras.contains(&camera) {
        bail!(
            "camera {camera} is not in this recording; it configures {}",
            join_or_none(&sorted(&inventory.cameras))
        );
    }
    let Reply::Image { png } = app.handle(Request::RequestImage { camera_id: camera }) else {
        bail!(
            "camera {camera} rendered nothing at {requested_s:.6} s: the scene is incomplete, or \
             no Vulkan device answered"
        )
    };
    // `<sim seconds>.png` with six decimals is the name Basilisk's camera module
    // gives its frames; the id in front keeps two eyes from colliding.
    let path = plan.out_dir.join(format!("cam{camera}-{requested_s:.6}.png"));
    std::fs::write(&path, &png)
        .with_context(|| format!("writing the frame to {}", path.display()))?;
    println!("frame: {}", path.display());
    Ok(())
}

/// Sorted names, for a stable report regardless of record order.
fn sorted<T: ToString>(names: &BTreeSet<T>) -> Vec<String> {
    names.iter().map(ToString::to_string).collect()
}

/// A comma-separated list, or the word `none` for the empty case.
fn join_or_none(names: &[String]) -> String {
    if names.is_empty() {
        "none".into()
    } else {
        names.join(", ")
    }
}

#[cfg(test)]
mod tests {
    //! Reading a start time the way `--epoch` offers one, and writing it back.

    use scene_core::scene::Epoch;

    use super::{format_epoch, parse_epoch};

    fn parsed(text: &str) -> Epoch {
        parse_epoch(text).unwrap_or_else(|err| panic!("{text:?} should read: {err}"))
    }

    #[test]
    fn a_date_alone_starts_the_day_at_midnight() {
        assert_eq!(
            parsed("2026-12-10"),
            Epoch { year: 2026, month: 12, day: 10, hours: 0, minutes: 0, seconds: 0.0 }
        );
    }

    #[test]
    fn a_time_attaches_to_the_date_by_t_or_by_a_space() {
        for text in ["2026-12-10T14:30", "2026-12-10 14:30", "2026-12-10T14:30:00"] {
            let epoch = parsed(text);
            assert_eq!((epoch.hours, epoch.minutes, epoch.seconds), (14, 30, 0.0), "{text}");
        }
    }

    #[test]
    fn fractional_seconds_and_a_zulu_suffix_are_read() {
        let epoch = parsed("2026-12-10T14:30:05.5Z");
        assert_eq!((epoch.hours, epoch.minutes, epoch.seconds), (14, 30, 5.5));
    }

    #[test]
    fn a_field_the_clock_cannot_show_is_refused_by_name() {
        for (text, complaint) in [
            ("2026-13-01", "month"),
            ("2026-12-32", "day"),
            ("2026-12-10T24:00", "hour"),
            ("2026-12-10T12:60", "minute"),
            ("2026-12-10T12:00:60", "second"),
        ] {
            let message = parse_epoch(text).expect_err("out of range").to_string();
            assert!(message.contains(complaint), "{text}: {message} does not name {complaint}");
        }
    }

    #[test]
    fn text_that_is_not_a_date_is_refused() {
        for text in
            ["", "2026-12", "12-10-2026", "last tuesday", "2026-12-10T12", "2026-12-10T12:00:00:00"]
        {
            assert!(parse_epoch(text).is_err(), "{text:?} is not a start time");
        }
    }

    #[test]
    fn what_is_written_back_reads_in_again() {
        for text in ["2026-12-10", "2026-12-10T14:30:05.500"] {
            let once = parsed(text);
            assert_eq!(once, parsed(&format_epoch(&once)), "round trip through the report");
        }
    }
}
