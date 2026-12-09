//! `scryer` — the headless scene generator application.
//!
//! Binds the two-way Basilisk scene wire and answers image requests with
//! Vulkan-rendered camera views. The Vulkan device lives on its own
//! dedicated thread (ash handles are neither `Send` nor `Sync`); the wire
//! side ships ticks and render jobs to it over a channel and blocks for
//! the frame, which the world's lockstep protocol makes harmless.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender};
use std::thread;
use std::time::Duration;

use anyhow::Context;
use clap::Parser;
use image::ImageEncoder;
use renderer_vk::{Frame, Renderer};
use scene_core::scene::SceneStore;
use tracing::{error, info, warn};
use viz_wire::{Reply, Request, VizHandler};

mod scene;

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

    /// Directory holding vendored scene assets.
    #[arg(long, default_value = "assets")]
    assets: String,

    /// Write every rendered image into this directory as a numbered PNG.
    /// A debug and conformance aid; off by default.
    #[arg(long)]
    dump_images: Option<PathBuf>,

    /// Draw planets without the grazing glow at their limb. The parity probes
    /// use it to render an A/B pair of the same world: what the glow adds is
    /// then visible as a difference, and what it must not touch - a body with
    /// no air - is shown to be identical. Off by default.
    #[arg(long)]
    no_glow: bool,
}

/// One unit of work for the renderer thread.
enum Job {
    /// A simulation tick: update the scene the next render will use.
    Tick(Box<viz_wire::pb::VizMessage>),
    /// Render the camera's view; the frame (or `None`) comes back.
    Image { camera_id: i64, reply: Sender<Option<Frame>> },
}

/// The renderer thread's inbox plus the wire-side handler.
struct App {
    jobs: Sender<Job>,
    /// Directory for `--dump-images`, if set.
    dump: Option<PathBuf>,
    /// Monotonic image counter for dump file names.
    images: AtomicU64,
}

impl App {
    /// Start the renderer thread and return its handle for the wire.
    fn start(assets: PathBuf, dump: Option<PathBuf>, glow: bool) -> anyhow::Result<Self> {
        let (jobs, inbox) = mpsc::channel();
        thread::Builder::new()
            .name("renderer".into())
            .spawn(move || renderer_main(inbox, &assets, glow))
            .context("spawning the renderer thread")?;
        Ok(Self { jobs, dump, images: AtomicU64::new(0) })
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

impl VizHandler for App {
    fn handle(&self, request: Request) -> Reply {
        match request {
            Request::Ping => Reply::Pong,
            Request::SimUpdate(message) => {
                let sim_ns = message.current_time.as_ref().map_or(0.0, |t| t.sim_time_elapsed);
                if self.jobs.send(Job::Tick(message)).is_err() {
                    error!("renderer thread is gone; refusing tick");
                    return Reply::Error;
                }
                tracing::debug!(sim_ns, "scene tick accepted");
                Reply::Ok
            }
            Request::RequestImage { camera_id } => {
                let (reply, waiting) = mpsc::channel();
                if self.jobs.send(Job::Image { camera_id, reply }).is_err() {
                    error!("renderer thread is gone; refusing image request");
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
