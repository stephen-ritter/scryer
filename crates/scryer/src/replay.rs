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
use tracing::info;
use viz_wire::recording::{ReadError, Recording, Stats, Tick};
use viz_wire::{Reply, Request, VizHandler};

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
        for fault in faults {
            println!("refused: {fault}");
        }
    }
}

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
                if faults.len() < 5 {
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

/// Play a recording through the running renderer.
///
/// # Errors
///
/// If the recording cannot be read, carries no camera, or cannot answer one of
/// the requested instants. Frames written before such a refusal stay on disk.
pub fn play(app: &App, plan: &Plan) -> anyhow::Result<()> {
    plan.validate()?;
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
                if refused.len() < 5 {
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
