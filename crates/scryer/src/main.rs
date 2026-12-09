//! `scryer` — the headless scene generator application.
//!
//! Binds the two-way Basilisk scene wire and answers image requests with
//! Vulkan-rendered camera views. The Vulkan device lives on its own
//! dedicated thread (ash handles are neither `Send` nor `Sync`); the wire
//! side ships ticks and render jobs to it over a channel and blocks for
//! the frame, which the world's lockstep protocol makes harmless.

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

/// Default bind endpoint matching Basilisk's `vizInterface` default port.
const DEFAULT_BIND: &str = "tcp://127.0.0.1:5556";

/// Longest a render request may occupy the wire before the world gets an
/// error back instead of hanging forever.
const RENDER_BUDGET: Duration = Duration::from_secs(60);

/// Upper bound on requested image dimensions; larger requests are
/// rejected rather than allocated.
const MAX_DIMENSION: u32 = 8192;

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
}

impl App {
    /// Start the renderer thread and return its handle for the wire.
    fn start() -> anyhow::Result<Self> {
        let (jobs, inbox) = mpsc::channel();
        thread::Builder::new()
            .name("renderer".into())
            .spawn(move || renderer_main(inbox))
            .context("spawning the renderer thread")?;
        Ok(Self { jobs })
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
                        Reply::Image { png: png_of(&frame) }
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
fn renderer_main(inbox: mpsc::Receiver<Job>) {
    let renderer = match Renderer::new() {
        Ok(renderer) => renderer,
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
    let mut renderer = renderer;
    let mut store = SceneStore::new();
    for job in inbox {
        match job {
            Job::Tick(message) => store.apply(&message),
            Job::Image { camera_id, reply } => {
                let frame = render(&mut renderer, &store, camera_id);
                let _ = reply.send(frame);
            }
        }
    }
}

/// Render one camera view from the stored scene.
///
/// Until the scene pipelines land, every view is the clear pass at the
/// camera's requested resolution: the wire contract, sizing, encoding,
/// and readback are all exercised for real.
fn render(renderer: &mut Renderer, store: &SceneStore, camera_id: i64) -> Option<Frame> {
    let config = store.camera(camera_id)?;
    let (width, height) = checked_dimensions(config.resolution)?;
    renderer
        .clear_frame([0.05, 0.05, 0.1, 1.0], width, height)
        .map_err(|err| error!(camera_id, %err, "render failed"))
        .ok()
}

/// Accept a camera resolution only if both sides fit `(0, MAX_DIMENSION]`.
fn checked_dimensions(resolution: [i64; 2]) -> Option<(u32, u32)> {
    let width = u32::try_from(resolution[0]).ok()?;
    let height = u32::try_from(resolution[1]).ok()?;
    if width > 0 && height > 0 && width <= MAX_DIMENSION && height <= MAX_DIMENSION {
        Some((width, height))
    } else {
        warn!(width, height, "rejecting out-of-range camera resolution");
        None
    }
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
    info!(bind = %args.bind, assets = %args.assets, "scryer starting");

    let app = App::start()?;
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
