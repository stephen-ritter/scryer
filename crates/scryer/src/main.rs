//! `scryer`: serves Basilisk's `vizInterface` socket and answers image requests
//! with Vulkan-rendered camera views.
//!
//! The Vulkan device lives on its own thread because `ash` handles are neither
//! `Send` nor `Sync`; the socket handler blocks on it, which lockstep permits.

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
use scene_scan::Scanner;
use tracing::{error, info, warn};
use viz_wire::scan::{ScanReply, ScanRequest};
use viz_wire::{Reply, Request, VizHandler};

mod eclipse;
mod gui;
mod replay;
mod scene;
mod ui;

/// Default bind endpoint matching Basilisk's `vizInterface` default port.
const DEFAULT_BIND: &str = "tcp://127.0.0.1:5556";

/// Longest a render request may block the socket before it is answered with an error.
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

    /// Render a recorded scene file as PNG frames, without a socket or a running simulation.
    #[arg(long, value_name = "FILE")]
    replay: Option<PathBuf>,

    /// With `--replay`: render at this sim time \[s\]. Repeatable.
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

    /// With `--replay`: the date and time the run started, like 2026-12-10 or 2026-12-10T14:30:05.
    #[arg(long, value_name = "DATE[T_TIME]", requires = "replay")]
    epoch: Option<String>,
}

/// One unit of work for the thread that owns the device.
pub(crate) enum Job {
    /// A simulation tick: update the scene the next render will use.
    Tick(Box<viz_wire::pb::VizMessage>),
    /// Render the camera's view; the frame (or `None`) comes back.
    Image { camera_id: i64, reply: Sender<Option<Frame>> },
    /// Cast rays at the scene; what they met comes back.
    Scan { request: Box<ScanRequest>, reply: Sender<ScanReply> },
    /// The socket server stopped, with the reason.
    ServerStopped(String),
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

    /// A plain sender for the channel, without the wake hook.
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

/// Socket request handler: forwards requests to the device thread and returns its answers.
pub(crate) struct RequestHandler {
    sink: Sink,
    /// Directory for `--dump-images`, if set.
    dump: Option<PathBuf>,
    /// Monotonic image counter for dump file names.
    images: AtomicU64,
    /// Sim time of the latest scene update [ns], as `f64` bits.
    sim_ns: AtomicU64,
}

/// Dump file name: the image counter, the sim time in seconds and the camera.
fn dump_name(image: u64, sim_s: f64, camera_id: i64) -> String {
    format!("{image:03}-t{sim_s:.3}-cam{camera_id}.png")
}

impl RequestHandler {
    pub(crate) const fn new(sink: Sink, dump: Option<PathBuf>) -> Self {
        Self { sink, dump, images: AtomicU64::new(0), sim_ns: AtomicU64::new(0) }
    }

    /// Save a rendered PNG under an ordered name; failures only warn.
    fn dump_image(&self, camera_id: i64, png: &[u8]) {
        let Some(dir) = &self.dump else {
            return;
        };
        let sim_s = f64::from_bits(self.sim_ns.load(Ordering::Relaxed)) * 1e-9;
        let name = dump_name(self.images.fetch_add(1, Ordering::Relaxed), sim_s, camera_id);
        if let Err(err) = std::fs::write(dir.join(name), png) {
            warn!(%err, "image dump failed");
        }
    }
}

impl VizHandler for RequestHandler {
    fn handle(&self, request: Request) -> Reply {
        match request {
            Request::Ping => Reply::Pong,
            Request::SimUpdate(message) => {
                let sim_ns = message.current_time.as_ref().map_or(0.0, |t| t.sim_time_elapsed);
                self.sim_ns.store(sim_ns.to_bits(), Ordering::Relaxed);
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
            Request::Scan(request) => {
                let (reply, waiting) = mpsc::channel();
                if !self.sink.deliver(Job::Scan { request, reply }) {
                    error!("the device thread is gone; refusing scan");
                    return Reply::Error;
                }
                waiting.recv_timeout(RENDER_BUDGET).map_or_else(
                    |err| {
                        error!(%err, "the scan did not finish in time");
                        Reply::Error
                    },
                    |scan| Reply::Scan(Box::new(scan)),
                )
            }
            Request::Unknown => Reply::Error,
        }
    }
}

/// The headless application: the request handler and its renderer thread.
struct App {
    handler: RequestHandler,
    /// Joined on shutdown so the Vulkan device is released first.
    renderer: thread::JoinHandle<()>,
}

impl App {
    /// Start the renderer thread.
    fn start(assets: PathBuf, dump: Option<PathBuf>, glow: bool) -> anyhow::Result<Self> {
        let (jobs, inbox) = mpsc::channel();
        if let Some(dir) = &dump {
            std::fs::create_dir_all(dir)
                .with_context(|| format!("creating the image dump directory {}", dir.display()))?;
        }
        let renderer = thread::Builder::new()
            .name("renderer".into())
            .spawn(move || renderer_main(inbox, &assets, glow))
            .context("spawning the renderer thread")?;
        Ok(Self { handler: RequestHandler::new(Sink::idle(jobs), dump), renderer })
    }

    /// Close the job channel and wait for the renderer thread to release the device.
    fn join(self) {
        let Self { handler, renderer } = self;
        drop(handler);
        if renderer.join().is_err() {
            warn!("the renderer thread panicked while shutting down");
        }
    }
}

impl VizHandler for App {
    fn handle(&self, request: Request) -> Reply {
        self.handler.handle(request)
    }
}

/// Renderer thread body: owns the device and the latest scene until the channel closes.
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
            without_a_device(inbox, &catalog);
            return;
        }
    };
    let mut store = SceneStore::new();
    let mut scanner = Scanner::new();
    for job in inbox {
        match job {
            Job::Tick(message) => store.apply(&message),
            Job::Scan { request, reply } => {
                let _ = reply.send(scanner.answer(&catalog, &store, &request));
            }
            Job::Image { camera_id, reply } => {
                let frame =
                    scene::render_view(&mut renderer, &mut gpu, &catalog, &store, camera_id, glow);
                let _ = reply.send(frame);
            }
            Job::ServerStopped(reason) => {
                warn!(reason, "the viz server stopped; nothing further will be served");
                break;
            }
        }
    }
    gpu.destroy(&mut renderer);
}

/// Renderer thread body without a GPU: scans are cast and image requests fail, so the
/// protocol goes on.
fn without_a_device(inbox: mpsc::Receiver<Job>, catalog: &scene_assets::Catalog) {
    let mut store = SceneStore::new();
    let mut scanner = Scanner::new();
    for job in inbox {
        match job {
            Job::Tick(message) => store.apply(&message),
            Job::Scan { request, reply } => {
                let _ = reply.send(scanner.answer(catalog, &store, &request));
            }
            Job::Image { reply, .. } => {
                let _ = reply.send(None);
            }
            Job::ServerStopped(_) => break,
        }
    }
}

/// Encode a rendered frame as PNG bytes.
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

    if args.gui {
        return gui::run(&args);
    }

    if let Some(source) = &args.replay {
        if args.list {
            return replay::describe(source);
        }
        // Parse the epoch before opening a device so a bad value fails fast.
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
            result.context("viz server stopped with an error")
        }
        signal = tokio::signal::ctrl_c() => {
            signal.context("installing the shutdown signal handler")?;
            info!("shutdown signal received");
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::dump_name;

    #[test]
    fn dump_names_carry_the_counter_the_sim_time_and_the_camera() {
        assert_eq!(dump_name(7, 12.5, 1), "007-t12.500-cam1.png");
        assert_eq!(dump_name(1234, 0.0, -1), "1234-t0.000-cam-1.png");
    }
}
