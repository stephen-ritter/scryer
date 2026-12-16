//! Offline playback of a recorded `vizInterface` stream.
//!
//! [`describe`] reports what a recording holds; [`play`] renders frames through
//! the same handler a live socket uses.

use std::collections::{BTreeSet, VecDeque};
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
    /// Render every Nth readable record; may run beside `times`.
    pub every: Option<u64>,
    /// Epoch to use when the recording carries none.
    pub epoch: Option<Epoch>,
}

impl Plan {
    /// Reject a zero `every` and create the output directory.
    fn validate(&self) -> anyhow::Result<()> {
        ensure!(self.every != Some(0), "--every counts records, so it must be at least 1");
        std::fs::create_dir_all(&self.out_dir)
            .with_context(|| format!("creating the output directory {}", self.out_dir.display()))?;
        Ok(())
    }
}

/// Parse `2026-12-10`, `2026-12-10T14:30` or `2026-12-10T14:30:05.5` as a UTC epoch.
///
/// A trailing `Z` is accepted and ignored.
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

/// Parse one integer date or time field within `low..=high`.
fn number(text: &str, name: &str, low: i32, high: i32) -> anyhow::Result<i32> {
    let value: i32 = text.parse().with_context(|| format!("{text:?} is not a whole {name}"))?;
    ensure!((low..=high).contains(&value), format!("{name} {value} is outside {low}..={high}"));
    Ok(value)
}

/// Format an epoch in the form [`parse_epoch`] reads.
fn format_epoch(epoch: &Epoch) -> String {
    if epoch.hours == 0 && epoch.minutes == 0 && epoch.seconds == 0.0 {
        return format!("{:04}-{:02}-{:02}", epoch.year, epoch.month, epoch.day);
    }
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:06.3}",
        epoch.year, epoch.month, epoch.day, epoch.hours, epoch.minutes, epoch.seconds
    )
}

/// A message carrying only the epoch, applied like any other message.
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

/// Summary of a recording's contents.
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
    /// The run epoch, if any record carried one.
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

    /// Print the report as machine-readable lines.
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
        let held_back = stats.refused().saturating_sub(faults.len() as u64);
        if held_back > 0 {
            println!("refused: {held_back} more, counted in the record line and not listed");
        }
    }
}

/// Refused records listed individually; the rest are only counted.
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

/// A whole recording held in memory for random access.
#[derive(Debug)]
pub struct Steps {
    /// Readable records in file order, preceded by the `--epoch` message if one was added.
    messages: Vec<pb::VizMessage>,
    /// Sim time of each record [s], parallel to `messages`.
    times: Vec<f64>,
    /// Records the reader refused.
    faults: u64,
}

impl Steps {
    /// Number of records.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.messages.len()
    }

    /// Whether no record was readable.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.messages.is_empty()
    }

    /// Records the reader refused.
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
    pub fn seek(&self, index: usize, store: &mut SceneStore) {
        let fresh = self.len().min(index.saturating_add(1));
        *store = SceneStore::new();
        for message in &self.messages[..fresh] {
            store.apply(message);
        }
    }
}

/// Read a whole recording into memory for the GUI.
///
/// `epoch` applies only when the file carries no epoch of its own.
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
        messages.insert(0, epoch_tick(epoch));
        times.insert(0, 0.0);
    }
    Ok(Steps { messages, times, faults })
}

/// Play a recording through the running renderer.
///
/// # Errors
///
/// If the recording cannot be read, carries no camera, or ends before a
/// requested time. Frames already written stay on disk.
pub fn play(app: &App, plan: &Plan) -> anyhow::Result<()> {
    plan.validate()?;
    if let Some(epoch) = &plan.epoch {
        // A record carrying its own epoch overrides this one.
        ensure!(
            matches!(app.handle(Request::SimUpdate(Box::new(epoch_tick(epoch)))), Reply::Ok),
            "the renderer refused the named epoch {epoch:?}"
        );
        info!(epoch = %format_epoch(epoch), "giving the scene the epoch named on the command line");
    }
    let mut recording = Recording::open(&plan.source)
        .with_context(|| format!("opening {}", plan.source.display()))?;
    let mut inventory = Inventory::default();
    // Pending times, ascending; each is answered by the first record at or after it.
    let mut owed: VecDeque<f64> = {
        let mut times = plan.times.clone();
        times.sort_by(f64::total_cmp);
        times.into()
    };
    let mut written = 0usize;
    let mut seen = 0u64;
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
        if !matches!(app.handle(Request::SimUpdate(tick.message)), Reply::Ok) {
            bail!(
                "the renderer refused the record at {at:.6} s; it is out of memory, out of a \
                 device, or gone"
            );
        }
        while let Some(requested) = owed.front().copied().filter(|requested| *requested <= at) {
            owed.pop_front();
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
    // With no times requested, render the final state.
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

/// Render the current scene and write it as a PNG, defaulting to the first camera.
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
    // Six decimals match Basilisk's camera module file names.
    let path = plan.out_dir.join(format!("cam{camera}-{requested_s:.6}.png"));
    std::fs::write(&path, &png)
        .with_context(|| format!("writing the frame to {}", path.display()))?;
    println!("frame: {}", path.display());
    Ok(())
}

/// The set's items as strings, in order.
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
