//! `scryer` — the headless scene generator application.
//!
//! Binds the two-way Basilisk scene wire and answers image requests with
//! Vulkan-rendered camera views; the Vulkan device lives on its own dedicated
//! thread (ash handles are neither `Send` nor `Sync`) and the wire blocks on it,
//! which the world's lockstep protocol makes harmless.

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

/// Longest a render request may occupy the wire; past it the world gets an
/// error back rather than waiting forever.
const RENDER_BUDGET: Duration = Duration::from_mins(1);

/// Command line surface of the renderer.
#[derive(Debug, Parser)]
#[command(name = "scryer", about = "Headless Basilisk scene generator")]
struct Args {
    /// `ZeroMQ` endpoint to bind as the scene renderer.
    #[arg(long, default_value = DEFAULT_BIND)]
    bind: String,

    /// Open a window showing the frames with a control panel over them; needs a display.
    #[arg(long, conflicts_with = "list")]
    gui: bool,

    /// Directory holding vendored scene assets.
    #[arg(long, default_value = "assets")]
    assets: String,

    /// Write every rendered image into this directory as a numbered PNG.
    #[arg(long)]
    dump_images: Option<PathBuf>,

    /// Draw planets without the grazing glow at their limb.
    #[arg(long)]
    no_glow: bool,

    /// Render a recorded scene file as PNG frames, with no socket and no world.
    #[arg(long, value_name = "FILE")]
    replay: Option<PathBuf>,

    /// With `--replay`: render at this sim time [s]. Repeatable.
    #[arg(long = "at", value_name = "SECONDS", requires = "replay")]
    times: Vec<f64>,

    /// With `--replay`: render every Nth readable record.
    #[arg(long, value_name = "N", requires = "replay")]
    every: Option<u64>,

    /// With `--replay`: which camera to draw; defaults to the first configured.
    #[arg(long, value_name = "ID", requires = "replay")]
    camera: Option<i64>,

    /// With `--replay`: where to write the frames.
    #[arg(long, value_name = "DIR", default_value = "replay-out", requires = "replay")]
    out_dir: PathBuf,

    /// With `--replay`: print what the recording holds and render nothing.
    #[arg(long, requires = "replay")]
    list: bool,

    /// With `--replay`: the date and time the flight started, like 2026-12-10 or 2026-12-10T14:30:05.
    #[arg(long, value_name = "DATE[T_TIME]", requires = "replay")]
    epoch: Option<String>,
}

/// One unit of work for the thread that owns the device.
pub(crate) enum Job {
    /// A simulation tick: update the scene the next render will use.
    Tick(Box<viz_wire::pb::VizMessage>),
    /// Render the camera's view; the frame (or `None`) comes back.
    Image { camera_id: i64, reply: Sender<Option<Frame>> },
    /// The wire stopped serving, with the reason; the panel shows it.
    WireStopped(String),
}

/// The device thread's inbox, and the way to tell it that something arrived.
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
    fn deliver(&self, job: Job) -> bool {
        if self.jobs.send(job).is_err() {
            return false;
        }
        (self.wake)();
        true
    }
}

/// The scene wire's half of the application: forward what the world asks for to
/// the thread that owns the device, and answer with what comes back. Shared by
/// the hidden renderer and the windowed one.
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
    /// The renderer thread itself, so a clean run waits for its Vulkan device
    /// to be released.
    renderer: thread::JoinHandle<()>,
}

impl App {
    /// Start the renderer thread and return its handle for the wire.
    fn start(assets: PathBuf, dump: Option<PathBuf>, glow: bool) -> anyhow::Result<Self> {
        let (jobs, inbox) = mpsc::channel();
        if let Some(dir) = &dump {
            // Make the directory before anything can render.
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
    /// ends its loop, which releases the device on that thread.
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
            // Stay alive and answer with refusals so the protocol contract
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
            // this loop running.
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

    // A window owns the device thread from here on; the wire moves to the
    // background.
    if args.gui {
        return gui::run(&args);
    }

    // Playing back a recording is its own program: no socket, no world, and
    // with `--list` not even a renderer.
    if let Some(source) = &args.replay {
        if args.list {
            return replay::describe(source);
        }
        // Reject an unreadable start time before a device is opened, so frames
        // are never drawn under lighting nobody chose.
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
