//! `scryer` — the headless scene generator application.
//!
//! Binds the two-way Basilisk scene wire and answers image requests with
//! Vulkan-rendered camera views. Until the renderer is wired in, image
//! requests are answered with a placeholder frame so the protocol contract
//! can fly end-to-end against a real world.

use std::sync::Mutex;

use anyhow::Context;
use clap::Parser;
use image::{ImageEncoder, RgbaImage};
use tracing::info;
use viz_wire::{Reply, Request, VizHandler};

/// Default bind endpoint matching Basilisk's `vizInterface` default port.
const DEFAULT_BIND: &str = "tcp://127.0.0.1:5556";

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

/// Placeholder scene responder: ticks are accepted, image requests get a
/// 1x1 black PNG. The rendering handler replaces this once the Vulkan
/// core lands.
#[derive(Default)]
struct StubHandler {
    last_tick: Mutex<Option<f64>>,
}

impl VizHandler for StubHandler {
    fn handle(&self, request: Request) -> Reply {
        match request {
            Request::Ping => Reply::Pong,
            Request::SimUpdate(message) => {
                let sim_ns = message.current_time.as_ref().map_or(0.0, |t| t.sim_time_elapsed);
                *self.last_tick.lock().expect("tick state lock poisoned") = Some(sim_ns);
                Reply::Ok
            }
            Request::RequestImage { camera_id } => {
                let sim_ns =
                    self.last_tick.lock().expect("tick state lock poisoned").unwrap_or(0.0);
                info!(camera_id, sim_ns, "image request accepted (placeholder frame)");
                Reply::Image { png: placeholder_png() }
            }
            Request::RequestInput => Reply::Input {
                payload: viz_wire::frames::encode_viz_input(&viz_wire::pb::VizInput::default()),
            },
            Request::Unknown => Reply::Error,
        }
    }
}

/// Encode a 1x1 black PNG, used only until real rendering lands.
fn placeholder_png() -> Vec<u8> {
    let img = RgbaImage::from_pixel(1, 1, image::Rgba([0, 0, 0, 255]));
    let mut png = Vec::new();
    image::codecs::png::PngEncoder::new(&mut png)
        .write_image(img.as_raw(), 1, 1, image::ExtendedColorType::Rgba8)
        .expect("encoding a 1x1 png cannot fail");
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

    let handler = StubHandler::default();
    tokio::select! {
        result = viz_wire::serve(&args.bind, &handler) => {
            result.context("scene wire server stopped with an error")
        }
        signal = tokio::signal::ctrl_c() => {
            signal.context("installing the shutdown signal handler")?;
            info!("shutdown signal received");
            Ok(())
        }
    }
}
