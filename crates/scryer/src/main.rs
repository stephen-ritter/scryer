//! `scryer` — the headless scene generator application.
//!
//! Binds the two-way Basilisk scene wire and answers image requests with
//! Vulkan-rendered camera views. The Vulkan device lives on its own
//! dedicated thread (ash handles are neither `Send` nor `Sync`); the wire
//! side ships ticks and render jobs to it over a channel and blocks for
//! the frame, which the world's lockstep protocol makes harmless.
//!
//! `--gui` opens a window instead of running unseen. The wire is served
//! exactly as before, on a thread of its own; what changes is that the device
//! thread also shows each frame it renders and answers a panel. One renderer
//! and one scene path serve both — a window copies nothing into a frame and a
//! frame into a window.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use anyhow::Context;
use clap::Parser;
use image::ImageEncoder;
use renderer_vk::{Frame, Renderer};
use scene_core::scene::SceneStore;
use tracing::{error, info, warn};
use viz_wire::{Reply, Request, VizHandler};

mod gui;
mod replay;
mod scene;
mod ui;

/// Default bind endpoint matching Basilisk's `vizInterface` default port.
const DEFAULT_BIND: &str = "tcp://127.0.0.1:5556";

/// Longest a render request may occupy the wire before the world gets an
/// error back instead of hanging forever.
const RENDER_BUDGET: Duration = Duration::from_mins(1);

/// Command line surface of the renderer.
#[derive(Debug, Parser)]
#[command(name = "scryer", about = "Headless Basilisk scene generator")]
struct Args {
    /// `ZeroMQ` endpoint to bind as the scene renderer.
    #[arg(long, default_value = DEFAULT_BIND)]
    bind: String,

    /// Open a window and show the frames in it, with a panel over them for the
    /// camera, the glow, and — with `--replay` — the instant to look at. The
    /// scene wire is served as it is without this flag: the window is a way of
    /// seeing the renderer work, not a second renderer. Needs a display.
    #[arg(long, conflicts_with = "list")]
    gui: bool,

    /// Directory holding vendored scene assets.
    #[arg(long, default_value = "assets")]
    assets: String,

    /// Write every rendered image into this directory as a numbered PNG, making
    /// the directory first. A debug and conformance aid; off by default.
    #[arg(long)]
    dump_images: Option<PathBuf>,

    /// Draw planets without the grazing glow at their limb. The parity probes
    /// use it to render an A/B pair of the same world: what the glow adds is
    /// then visible as a difference, and what it must not touch - a body with
    /// no air - is shown to be identical. Off by default.
    #[arg(long)]
    no_glow: bool,

    /// Render a recorded flight instead of serving the wire: read the scene file
    /// Basilisk's file mode wrote, and draw its camera views as PNGs. The same
    /// decode, scene assembly and renderer a live world drives, with no world and
    /// no `ZeroMQ` in sight.
    #[arg(long, value_name = "FILE")]
    replay: Option<PathBuf>,

    /// With `--replay`: render at this sim time [s]. Repeatable. Without it and
    /// without `--every`, one frame of the last state is written.
    #[arg(long = "at", value_name = "SECONDS", requires = "replay")]
    times: Vec<f64>,

    /// With `--replay`: render every Nth readable record.
    #[arg(long, value_name = "N", requires = "replay")]
    every: Option<u64>,

    /// With `--replay`: which camera to draw. Defaults to the first the recording
    /// configures.
    #[arg(long, value_name = "ID", requires = "replay")]
    camera: Option<i64>,

    /// With `--replay`: where to write the frames.
    #[arg(long, value_name = "DIR", default_value = "replay-out", requires = "replay")]
    out_dir: PathBuf,

    /// With `--replay`: print what the recording holds and render nothing. Needs
    /// no Vulkan device.
    #[arg(long, requires = "replay")]
    list: bool,

    /// With `--replay`: the date and time the flight started, like 2026-12-10 or
    /// 2026-12-10T14:30:05. Basilisk sends the epoch once, in its first messages,
    /// and 2.12.2's headless-camera path can drop exactly those - a file missing
    /// them has no sun direction, which `--list` reports. A recording that does
    /// carry an epoch keeps it.
    #[arg(long, value_name = "DATE[T_TIME]", requires = "replay")]
    epoch: Option<String>,
}

/// One unit of work for the thread that owns the device.
pub(crate) enum Job {
    /// A simulation tick: update the scene the next render will use.
    Tick(Box<viz_wire::pb::VizMessage>),
    /// Render the camera's view; the frame (or `None`) comes back.
    Image { camera_id: i64, reply: Sender<Option<Frame>> },
    /// The wire stopped serving, with the reason. A window that still says
    /// "listening on" after this is telling the operator something untrue.
    WireStopped(String),
}

/// The device thread's inbox, and the way to tell it that something arrived.
///
/// A headless renderer blocks on `recv`, so an arrival needs no notice. A window
/// sits in an event loop that only looks at the channel when it is woken, so for
/// it the notice is what the delivery is. One sender covers both, and the head
/// of a window's event loop can wake it without knowing anything about wires.
#[derive(Clone)]
pub(crate) struct Sink {
    jobs: Sender<Job>,
    wake: Arc<dyn Fn() + Send + Sync>,
}

impl Sink {
    /// A sink for a thread that is already waiting on the channel.
    fn idle(jobs: Sender<Job>) -> Self {
        Self { jobs, wake: Arc::new(|| {}) }
    }

    /// A sink for a thread that has to be woken before it looks.
    pub(crate) fn waking(jobs: Sender<Job>, wake: impl Fn() + Send + Sync + 'static) -> Self {
        Self { jobs, wake: Arc::new(wake) }
    }

    /// The channel's own end, for a thread that must report something without
    /// being able to answer for it.
    pub(crate) fn sender(&self) -> Sender<Job> {
        self.jobs.clone()
    }

    /// Hand a job over, then wake whoever is to run it.
    ///
    /// That order is the whole contract: a receiver that went back to sleep
    /// between the job landing and the wake would sleep through the job it was
    /// just sent, and the world would be waiting for a frame nobody knew about.
    fn deliver(&self, job: Job) -> bool {
        if self.jobs.send(job).is_err() {
            return false;
        }
        (self.wake)();
        true
    }
}

/// The scene wire's half of the application: forward what the world asks for to
/// the thread that owns the device, and answer with what comes back.
///
/// Kept apart from how the device thread is reached, so the same answers serve a
/// hidden renderer and a windowed one.
pub(crate) struct Wire {
    sink: Sink,
    /// Directory for `--dump-images`, if set.
    dump: Option<PathBuf>,
    /// Monotonic image counter for dump file names.
    images: AtomicU64,
}

impl Wire {
    pub(crate) const fn new(sink: Sink, dump: Option<PathBuf>) -> Self {
        Self { sink, dump, images: AtomicU64::new(0) }
    }

    /// Save a rendered PNG under a stable, ordered name. Failures warn;
    /// the wire answer never depends on the dump.
    fn dump_image(&self, camera_id: i64, png: &[u8]) {
        let Some(dir) = &self.dump else {
            return;
        };
        let name =
            format!("{:03}-cam{}.png", self.images.fetch_add(1, Ordering::Relaxed), camera_id);
        if let Err(err) = std::fs::write(dir.join(name), png) {
            warn!(%err, "image dump failed");
        }
    }
}

impl VizHandler for Wire {
    fn handle(&self, request: Request) -> Reply {
        match request {
            Request::Ping => Reply::Pong,
            Request::SimUpdate(message) => {
                let sim_ns = message.current_time.as_ref().map_or(0.0, |t| t.sim_time_elapsed);
                if !self.sink.deliver(Job::Tick(message)) {
                    error!("the device thread is gone; refusing tick");
                    return Reply::Error;
                }
                tracing::debug!(sim_ns, "scene tick accepted");
                Reply::Ok
            }
            Request::RequestImage { camera_id } => {
                let (reply, waiting) = mpsc::channel();
                if !self.sink.deliver(Job::Image { camera_id, reply }) {
                    error!("the device thread is gone; refusing image request");
                    return Reply::Error;
                }
                match waiting.recv_timeout(RENDER_BUDGET) {
                    Ok(Some(frame)) => {
                        info!(camera_id, w = frame.width, h = frame.height, "image rendered");
                        let png = png_of(&frame);
                        self.dump_image(camera_id, &png);
                        Reply::Image { png }
                    }
                    Ok(None) => {
                        warn!(camera_id, "no frame: unknown camera or render failure");
                        Reply::Error
                    }
                    Err(err) => {
                        error!(camera_id, %err, "render did not finish in time");
                        Reply::Error
                    }
                }
            }
            Request::RequestInput => Reply::Input {
                payload: viz_wire::frames::encode_viz_input(&viz_wire::pb::VizInput::default()),
            },
            Request::Unknown => Reply::Error,
        }
    }
}

/// The hidden renderer: the wire's answers, plus the thread that renders them.
struct App {
    wire: Wire,
    /// The renderer thread itself, so a run that ends cleanly can wait for its
    /// Vulkan device to be released rather than exiting underneath it.
    renderer: thread::JoinHandle<()>,
}

impl App {
    /// Start the renderer thread and return its handle for the wire.
    fn start(assets: PathBuf, dump: Option<PathBuf>, glow: bool) -> anyhow::Result<Self> {
        let (jobs, inbox) = mpsc::channel();
        if let Some(dir) = &dump {
            // Make the directory before anything can render. It used to be created
            // by nothing at all, so a first run with `--dump-images frames` warned
            // `No such file or directory` once per image, under a log that reported
            // every one of those images as rendered - the one output of this flag
            // was missing and the only trace of why was a warning per frame.
            std::fs::create_dir_all(dir)
                .with_context(|| format!("creating the image dump directory {}", dir.display()))?;
        }
        let renderer = thread::Builder::new()
            .name("renderer".into())
            .spawn(move || renderer_main(inbox, &assets, glow))
            .context("spawning the renderer thread")?;
        Ok(Self { wire: Wire::new(Sink::idle(jobs), dump), renderer })
    }

    /// Hang up and wait for the renderer thread to finish. Dropping the inbox
    /// ends its loop, which releases the device on that thread; exiting before it
    /// does is how a clean run turns into a crash on shutdown.
    fn join(self) {
        let Self { wire, renderer } = self;
        drop(wire);
        if renderer.join().is_err() {
            warn!("the renderer thread panicked while shutting down");
        }
    }
}

impl VizHandler for App {
    fn handle(&self, request: Request) -> Reply {
        self.wire.handle(request)
    }
}

/// The renderer thread body: own the device, keep the latest scene, and
/// answer jobs until the wire side hangs up.
fn renderer_main(inbox: mpsc::Receiver<Job>, assets: &std::path::Path, glow: bool) {
    let catalog = scene_assets::Catalog::load(assets);
    let devices = Renderer::new().and_then(|mut renderer| {
        let gpu = scene::SceneGpu::new(&mut renderer, &catalog)?;
        Ok((renderer, gpu))
    });
    let (mut renderer, mut gpu) = match devices {
        Ok(pair) => pair,
        Err(err) => {
            error!(%err, "vulkan device unavailable; image requests will fail");
            // Stay alive and refuse politely so the protocol contract
            // remains observable even without a GPU.
            for job in inbox {
                if let Job::Image { reply, .. } = job {
                    let _ = reply.send(None);
                }
            }
            return;
        }
    };
    let mut store = SceneStore::new();
    for job in inbox {
        match job {
            Job::Tick(message) => store.apply(&message),
            Job::Image { camera_id, reply } => {
                let frame =
                    scene::render_view(&mut renderer, &mut gpu, &catalog, &store, camera_id, glow);
                let _ = reply.send(frame);
            }
            // Headless serves from this thread, so the wire cannot stop and leave
            // this loop running. Should it ever happen, nothing else can arrive.
            Job::WireStopped(reason) => {
                warn!(reason, "the scene wire stopped; nothing further will be served");
                break;
            }
        }
    }
    gpu.destroy(&mut renderer);
}

/// Encode a rendered frame as PNG bytes, exactly what the wire expects
/// after the 4-byte big-endian length.
fn png_of(frame: &Frame) -> Vec<u8> {
    let mut png = Vec::new();
    image::codecs::png::PngEncoder::new(&mut png)
        .write_image(&frame.pixels, frame.width, frame.height, image::ExtendedColorType::Rgba8)
        .expect("an in-bounds rgba8 png encode cannot fail");
    png
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let args = Args::parse();

    // A window owns its thread from here on, including the device: winit requires
    // it, and the wire is the thing that moves to the background.
    if args.gui {
        return gui::run(&args);
    }

    // Playing back a recording is its own program: no socket, no world, and with
    // `--list` not even a renderer.
    if let Some(source) = &args.replay {
        if args.list {
            return replay::describe(source);
        }
        // Rejected before a device is opened: a start time that cannot be read
        // should say so now, not after frames have been drawn under lighting nobody
        // chose.
        let epoch = args.epoch.as_deref().map(replay::parse_epoch).transpose()?;
        info!(
            recording = %source.display(),
            out = %args.out_dir.display(),
            assets = %args.assets,
            glow = !args.no_glow,
            "scryer is playing back a recording"
        );
        let app = App::start(args.assets.into(), None, !args.no_glow)?;
        let plan = replay::Plan {
            source: source.clone(),
            out_dir: args.out_dir.clone(),
            camera: args.camera,
            times: args.times.clone(),
            every: args.every,
            epoch,
        };
        let result = replay::play(&app, &plan);
        app.join();
        return result.with_context(|| format!("playing {}", source.display()));
    }

    info!(
        bind = %args.bind,
        assets = %args.assets,
        glow = !args.no_glow,
        "scryer starting"
    );

    let app = App::start(args.assets.into(), args.dump_images.clone(), !args.no_glow)?;
    tokio::select! {
        result = viz_wire::serve(&args.bind, &app) => {
            result.context("scene wire server stopped with an error")
        }
        signal = tokio::signal::ctrl_c() => {
            signal.context("installing the shutdown signal handler")?;
            info!("shutdown signal received");
            Ok(())
        }
    }
}
