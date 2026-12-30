//! `--gui`: shows rendered frames under a control panel.
//!
//! The window thread owns the Vulkan device; the socket server runs on a background thread.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Context, Error};
use gui_vk::Window as Surface;
use renderer_vk::{Frame, Renderer};
use scene_core::scene::SceneStore;
use scene_scan::Scanner;
use tracing::{debug, error, info, warn};
use viz_wire::scan::ScanReply;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowAttributes, WindowId};

use crate::replay::{self, Steps};
use crate::scene::{self, SceneGpu};
use crate::ui::{self, Camera, Intent, Playback, Status};
use crate::{png_of, Args, Job, RequestHandler, Sink};

/// The window's starting size, in logical points.
const START_SIZE: LogicalSize<u32> = LogicalSize::new(1280, 720);

/// Minimum window size, in logical points.
const MIN_SIZE: LogicalSize<u32> = LogicalSize::new(320, 240);

/// Minimum interval between recording steps, and the retry delay for a view that cannot render yet.
const STEP_GAP: Duration = Duration::from_millis(200);

/// Window passes longer than this log a warning.
const PASS_WARNING: Duration = Duration::from_millis(500);

/// Open a window and run it until it closes.
///
/// # Errors
///
/// If a recording cannot be read, no display is reachable, or the device cannot
/// present to a window.
pub fn run(args: &Args) -> Result<(), Error> {
    let setup = Setup::read(args)?;
    let event_loop = EventLoop::new()
        .context("opening a window: this needs a display server and a desktop session")?;
    event_loop.set_control_flow(ControlFlow::Wait);
    let mut viewer = Viewer::new(setup, event_loop.create_proxy());
    event_loop.run_app(&mut viewer).context("the window event loop ended badly")?;
    viewer.failure.map_or(Ok(()), Err)
}

/// Window settings resolved from the command line.
#[derive(Debug)]
struct Setup {
    /// Bind endpoint; unused during playback.
    bind: String,
    /// Scene asset directory.
    assets: PathBuf,
    /// `--dump-images` directory.
    dump: Option<PathBuf>,
    /// Directory `save frame` writes to.
    save_dir: PathBuf,
    /// Whether the limb glow starts on.
    glow: bool,
    /// The recording, if playing one.
    steps: Option<Steps>,
}

impl Setup {
    /// Build from the command line, loading the recording if one is named.
    fn read(args: &Args) -> Result<Self, Error> {
        let steps = match &args.replay {
            Some(source) => {
                let epoch = args.epoch.as_deref().map(replay::parse_epoch).transpose()?;
                Some(
                    replay::load(source, epoch.as_ref())
                        .with_context(|| format!("playing {} in a window", source.display()))?,
                )
            }
            None => None,
        };
        Ok(Self {
            bind: args.bind.clone(),
            assets: args.assets.clone().into(),
            dump: args.dump_images.clone(),
            save_dir: args
                .replay
                .as_ref()
                .map_or_else(|| PathBuf::from("."), |_| args.out_dir.clone()),
            glow: !args.no_glow,
            steps,
        })
    }

    /// The initial scene: the recording's first record, or an empty scene.
    fn opening_scene(&self) -> SceneStore {
        let mut store = SceneStore::new();
        if let Some(steps) = &self.steps {
            steps.seek(0, &mut store);
        }
        store
    }

    /// Whether the window plays a recording.
    const fn is_recording(&self) -> bool {
        self.steps.is_some()
    }
}

/// Renderer, scene and presentation state for an open window.
struct Device {
    renderer: Renderer,
    gpu: SceneGpu,
    catalog: scene_assets::Catalog,
    store: SceneStore,
    scanner: Scanner,
    window: Window,
    surface: Surface,
}

/// Result of one window pass.
struct Shown {
    /// What the panel requested.
    intent: Intent,
    /// Sim time of the scene that was drawn.
    seconds: Option<f64>,
    /// When egui next wants a frame.
    repaint_after: Option<Duration>,
}

/// The window's application state.
struct Viewer {
    setup: Setup,
    /// Vulkan state; `None` until the window opens.
    device: Option<Device>,
    /// Jobs from the socket server.
    inbox: Option<Receiver<Job>>,
    /// Socket server thread.
    server: Option<JoinHandle<()>>,
    /// Why the socket server stopped, if it has.
    server_failure: Option<String>,
    /// When the scene was last painted, for pacing.
    last_scene_paint: Option<Instant>,
    /// Wakes the event loop from another thread.
    wake: EventLoopProxy<()>,
    /// The camera the window shows.
    camera: Option<i64>,
    /// Whether the limb glow is drawn.
    glow: bool,
    /// Ticks applied since the window opened.
    ticks: u64,
    /// The scene changed since the last paint.
    dirty: bool,
    /// When egui next wants a frame.
    repaint_after: Option<Duration>,
    /// Index of the record shown.
    at: usize,
    /// Whether the recording is playing.
    playing: bool,
    /// When to take the next playback step.
    next_step: Option<Instant>,
    /// Last title set, to skip redundant updates.
    title: String,
    /// Why the window stopped, if it failed.
    failure: Option<Error>,
}

impl Viewer {
    const fn new(setup: Setup, wake: EventLoopProxy<()>) -> Self {
        let playing = setup.is_recording();
        Self {
            setup,
            device: None,
            inbox: None,
            server: None,
            server_failure: None,
            last_scene_paint: None,
            wake,
            camera: None,
            glow: true,
            ticks: 0,
            dirty: true,
            repaint_after: None,
            at: 0,
            playing,
            next_step: None,
            title: String::new(),
            failure: None,
        }
    }

    /// Open the device, the window and the socket server.
    fn open(&mut self, event_loop: &ActiveEventLoop) -> Result<(), Error> {
        let mut renderer =
            gui_vk::open_renderer().context("opening a Vulkan device a window can present on")?;
        let catalog = scene_assets::Catalog::load(&self.setup.assets);
        let gpu = match SceneGpu::new(&mut renderer, &catalog) {
            Ok(gpu) => gpu,
            Err(err) => {
                return Err(Error::new(err).context("building the scene's textures on the device"));
            }
        };
        let attributes = WindowAttributes::default()
            .with_title("scryer")
            .with_inner_size(START_SIZE)
            .with_min_inner_size(MIN_SIZE);
        let window = match event_loop.create_window(attributes) {
            Ok(window) => window,
            Err(err) => {
                gpu.destroy(&mut renderer);
                return Err(Error::new(err).context("creating the window"));
            }
        };
        let surface = match Surface::new(&renderer.handles(), &window) {
            Ok(surface) => surface,
            Err(err) => {
                drop(window);
                gpu.destroy(&mut renderer);
                return Err(Error::new(err).context("showing a window on this device"));
            }
        };

        // The sender wakes this event loop so jobs are handled promptly.
        let (jobs, inbox) = mpsc::channel();
        let proxy = self.wake.clone();
        let sink = Sink::waking(jobs, move || {
            let _ = proxy.send_event(());
        });
        let reported = sink.sender();
        let handler = RequestHandler::new(sink, self.setup.dump.clone());
        self.inbox = Some(inbox);
        if self.setup.is_recording() {
            // Playback never binds the socket.
            drop(handler);
            info!(
                records = self.setup.steps.as_ref().map_or(0, Steps::len),
                "playing a recording in a window"
            );
        } else {
            let bind = self.setup.bind.clone();
            self.server = Some(spawn_server(handler, bind, reported)?);
        }
        self.device = Some(Device {
            renderer,
            gpu,
            catalog,
            store: self.setup.opening_scene(),
            scanner: Scanner::new(),
            window,
            surface,
        });
        Ok(())
    }

    /// Apply queued jobs, rendering image requests at the camera's own resolution.
    fn drain(&mut self) -> u32 {
        let Some(inbox) = self.inbox.as_ref() else { return 0 };
        let mut applied = 0_u32;
        loop {
            match inbox.try_recv() {
                Ok(Job::Tick(message)) => {
                    if let Some(device) = &mut self.device {
                        device.store.apply(&message);
                    }
                    self.ticks += 1;
                    self.dirty = true;
                }
                Ok(Job::Image { camera_id, reply }) => {
                    let frame = match &mut self.device {
                        Some(device) => scene::render_view(
                            &mut device.renderer,
                            &mut device.gpu,
                            &device.catalog,
                            &device.store,
                            camera_id,
                            self.glow,
                        ),
                        None => None,
                    };
                    self.dirty |= frame.is_some();
                    if reply.send(frame).is_err() {
                        warn!("the world hung up before the frame was delivered");
                    }
                }
                Ok(Job::Scan { request, reply }) => {
                    let scan = self.device.as_mut().map_or_else(
                        || ScanReply::refused("the window has no scene yet"),
                        |device| device.scanner.answer(&device.catalog, &device.store, &request),
                    );
                    if reply.send(scan).is_err() {
                        warn!("the world hung up before the scan was delivered");
                    }
                }
                Ok(Job::ServerStopped(reason)) => {
                    warn!(%reason, "the window will receive nothing more");
                    self.server_failure = Some(reason);
                }
                Err(TryRecvError::Empty | TryRecvError::Disconnected) => {
                    self.check_server();
                    return applied;
                }
            }
            applied += 1;
        }
    }

    /// Report a server thread that ended without sending `ServerStopped`, such as a panic.
    fn check_server(&mut self) {
        if self.server_failure.is_some()
            || !self.server.as_ref().is_some_and(JoinHandle::is_finished)
        {
            return;
        }
        let reason = match self.server.take().map(JoinHandle::join) {
            Some(Err(_)) => "the viz server thread panicked",
            _ => "the viz server thread exited",
        };
        error!("{reason}");
        self.server_failure = Some(reason.to_owned());
    }

    /// Draw one frame, then act on the panel's requests.
    fn redraw(&mut self, event_loop: &ActiveEventLoop) {
        let pass = Instant::now();
        let applied = self.drain();
        if self.device.is_none() {
            return;
        }
        let shown = match self.draw_once(event_loop) {
            Ok(shown) => shown,
            Err(err) => {
                self.failure = Some(err.context("showing a frame in the window"));
                event_loop.exit();
                return;
            }
        };
        let took = pass.elapsed();
        if took > PASS_WARNING {
            warn!(?took, applied, "the window spent a long time in one pass");
        }
        self.repaint_after = shown.repaint_after;
        let Shown { intent, seconds, .. } = shown;
        if intent.is_empty() {
            return;
        }
        if let Some(camera) = intent.camera {
            self.camera = Some(camera);
            self.dirty = true;
        }
        if let Some(glow) = intent.glow {
            self.glow = glow;
            self.dirty = true;
        }
        if let Some(index) = intent.seek {
            self.seek(index);
        }
        if let Some(playing) = intent.playing {
            self.playing = playing;
            self.next_step = playing.then(|| Instant::now() + STEP_GAP);
        }
        if intent.save {
            let frame = self.device.as_ref().and_then(|device| device.surface.frame());
            save_frame(frame, self.camera, seconds, &self.setup.save_dir);
        }
        if intent.quit {
            event_loop.exit();
        }
    }

    /// Draw the scene and the panel.
    fn draw_once(&mut self, event_loop: &ActiveEventLoop) -> Result<Shown, Error> {
        let bind = self.setup.bind.clone();
        let playback = self.setup.steps.as_ref().map(|steps| Playback {
            steps: steps.len(),
            at: self.at,
            playing: self.playing,
            faults: steps.faults(),
        });
        let device = self.device.as_mut().ok_or_else(|| {
            Error::msg("the window has no device to draw with, and should not have opened")
        })?;
        let cameras: Vec<Camera> = device
            .store
            .cameras()
            .map(|config| Camera { id: config.camera_id, label: ui::camera_label(config) })
            .collect();
        // During playback the clock follows the record shown.
        let seconds = match (
            &self.setup.steps,
            self.setup.steps.as_ref().and_then(|steps| steps.time(self.at)),
        ) {
            (Some(_), Some(at_record)) => Some(at_record),
            _ => device.store.tick().map(|tick| tick.sim_time_ns / 1e9),
        };
        let mut status = Status {
            bind: &bind,
            cameras,
            camera: self.camera,
            sim_seconds: seconds,
            ticks: self.ticks,
            has_frame: device.surface.has_frame(),
            glow: self.glow,
            playback,
            server_failure: self.server_failure.as_deref(),
        };
        // Fall back to the first camera when the selected one is gone.
        if !status.camera.is_some_and(|id| status.has_camera(id)) {
            status.camera = status.default_camera();
        }
        if status.camera != self.camera {
            self.camera = status.camera;
            self.dirty = true;
        }

        let mut deferred: Option<Duration> = None;
        let since = self.last_scene_paint.map(|at| at.elapsed());
        match scene_paint(self.dirty && self.camera.is_some(), since, SCENE_GAP) {
            ScenePaint::Now => {
                self.dirty = false;
                self.last_scene_paint = Some(Instant::now());
                let (width, height) = device.surface.extent();
                let camera = self.camera.unwrap_or_default();
                if let Some(frame) = scene::render_view_sized(
                    &mut device.renderer,
                    &mut device.gpu,
                    &device.catalog,
                    &device.store,
                    camera,
                    Some((width, height)),
                    self.glow,
                ) {
                    device.surface.set_frame(frame);
                } else {
                    // Not drawable yet (no sun, or the camera's parent is unknown); retry shortly.
                    debug!(camera, "the window's view could not be rendered yet");
                    self.dirty = true;
                    event_loop.set_control_flow(ControlFlow::WaitUntil(Instant::now() + STEP_GAP));
                }
            }
            ScenePaint::Due(remaining) => deferred = Some(remaining),
            ScenePaint::Settled => {}
        }

        let mut intent = Intent::default();
        let drawn = {
            let handles = device.renderer.handles();
            device.surface.draw(&handles, event_loop, &device.window, |ctx| {
                ui::panel(ctx, &status, &mut intent);
            })
        }?;
        let title = title_for(&status, self.at);
        if title != self.title {
            device.window.set_title(&title);
            self.title = title;
        }
        Ok(Shown { intent, seconds, repaint_after: earlier(drawn.repaint_after, deferred) })
    }

    /// Show record `index`.
    fn seek(&mut self, index: usize) {
        self.at = index;
        if let (Some(steps), Some(device)) = (&self.setup.steps, &mut self.device) {
            steps.seek(index, &mut device.store);
        }
        self.dirty = true;
    }

    /// Whether the next playback step is due.
    fn step_is_due(&self) -> bool {
        let Some(steps) = &self.setup.steps else { return false };
        self.playing
            && !steps.is_empty()
            && self.at + 1 < steps.len()
            && self.next_step.is_none_or(|due| Instant::now() >= due)
    }

    /// Advance playback by one record, stopping at the end.
    fn advance(&mut self) {
        let last = self.setup.steps.as_ref().map_or(0, Steps::len).saturating_sub(1);
        let next = self.at.min(last.saturating_sub(1)) + 1;
        self.seek(next);
        if next >= last {
            self.playing = false;
            self.next_step = None;
            info!(records = last + 1, "the recording reached its end");
        } else {
            self.next_step = Some(Instant::now() + STEP_GAP);
        }
        debug!(record = self.at, "the recording stepped");
    }

    /// Release Vulkan objects: swapchain, scene textures, then the device.
    fn close_device(&mut self) {
        let Some(device) = self.device.take() else { return };
        let Device { mut renderer, gpu, catalog: _, store: _, scanner: _, window, surface } =
            device;
        surface.destroy(&renderer.handles());
        gpu.destroy(&mut renderer);
        drop(window);
    }
}

impl ApplicationHandler for Viewer {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.failure.is_some() {
            return;
        }
        if self.device.is_some() {
            // Resumed after a suspend: keep the existing window.
            self.dirty = true;
            self.redraw(event_loop);
            return;
        }
        self.glow = self.setup.glow;
        match self.open(event_loop) {
            Ok(()) => {
                let source = if self.setup.is_recording() {
                    "a recording"
                } else {
                    self.setup.bind.as_str()
                };
                info!(
                    source,
                    assets = %self.setup.assets.display(),
                    glow = self.glow,
                    "scryer is showing a window"
                );
                self.redraw(event_loop);
            }
            Err(err) => {
                self.failure = Some(err);
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        if event == WindowEvent::RedrawRequested {
            self.redraw(event_loop);
            return;
        }
        let repaint = if let Some(device) = &mut self.device {
            device.surface.on_window_event(&device.window, &event).repaint
        } else {
            false
        };
        // A resize redraws below; skip egui's repaint request for it.
        let resized = matches!(event, WindowEvent::Resized(_));
        match event {
            WindowEvent::CloseRequested
            | WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        state: ElementState::Pressed,
                        logical_key: Key::Named(NamedKey::Escape),
                        repeat: false,
                        ..
                    },
                ..
            } => event_loop.exit(),
            WindowEvent::Resized(_) => {
                self.dirty = true;
                self.redraw(event_loop);
            }
            _ => {}
        }
        if repaint && !resized {
            self.redraw(event_loop);
        }
    }

    fn user_event(&mut self, event_loop: &ActiveEventLoop, _event: ()) {
        self.redraw(event_loop);
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.inbox.as_ref().is_some_and(|inbox| inbox.try_recv().is_ok()) {
            self.redraw(event_loop);
        } else if self.step_is_due() {
            self.advance();
            self.redraw(event_loop);
        }
        let owed = self.repaint_after.take().map(|delay| Instant::now() + delay);
        event_loop.set_control_flow(
            earlier(owed, self.next_step).map_or(ControlFlow::Wait, ControlFlow::WaitUntil),
        );
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        self.close_device();
    }
}

/// The window title: record or sim time, and camera.
fn title_for(status: &Status<'_>, at: usize) -> String {
    let view = match status.playback {
        Some(playback) if playback.steps > 0 => {
            format!("record {} of {}", at + 1, playback.steps)
        }
        _ => format!("sim {}", ui::clock(status.sim_seconds)),
    };
    let camera = status.camera.map_or_else(|| "no camera".to_owned(), |id| format!("cam {id}"));
    format!("scryer — {view} · {camera}")
}

/// Serve the socket on its own thread, reporting failure to the panel.
fn spawn_server(
    handler: RequestHandler,
    bind: String,
    report: mpsc::Sender<Job>,
) -> Result<JoinHandle<()>, Error> {
    thread::Builder::new()
        .name("viz-server".into())
        .spawn(move || match tokio::runtime::Builder::new_current_thread().enable_all().build() {
            Ok(runtime) => {
                if let Err(err) = runtime.block_on(viz_wire::serve(&bind, &handler)) {
                    error!(%err, %bind, "the viz server stopped with an error");
                    let _ = report.send(Job::ServerStopped(err.to_string()));
                }
            }
            Err(err) => {
                error!(%err, "no runtime for the viz server; the world will get no answer");
                let _ = report.send(Job::ServerStopped(err.to_string()));
            }
        })
        .context("starting the viz server thread")
}

/// Minimum interval between scene paints in the window.
const SCENE_GAP: Duration = Duration::from_millis(66);

/// Whether to paint the window's scene on this pass.
#[derive(Debug, PartialEq)]
enum ScenePaint {
    /// Paint it.
    Now,
    /// Stale, but wait this much longer.
    Due(Duration),
    /// Nothing is stale.
    Settled,
}

/// Decide whether to paint, given staleness and time since the last paint.
fn scene_paint(dirty: bool, since: Option<Duration>, gap: Duration) -> ScenePaint {
    if !dirty {
        return ScenePaint::Settled;
    }
    match since {
        None => ScenePaint::Now,
        Some(elapsed) if elapsed >= gap => ScenePaint::Now,
        Some(elapsed) => ScenePaint::Due(gap.saturating_sub(elapsed)),
    }
}

/// The earlier of two optional values.
fn earlier<T: Ord>(a: Option<T>, b: Option<T>) -> Option<T> {
    match (a, b) {
        (Some(one), Some(other)) => Some(one.min(other)),
        (one, other) => one.or(other),
    }
}

/// Save the shown frame as a PNG named for its time and camera; failures only warn.
fn save_frame(frame: Option<&Frame>, camera: Option<i64>, seconds: Option<f64>, dir: &Path) {
    let Some(frame) = frame else {
        warn!("there is nothing rendered to save");
        return;
    };
    let name = format!("window-{:09.3}-cam{}.png", seconds.unwrap_or(0.0), camera.unwrap_or(-1));
    if let Err(err) = std::fs::write(dir.join(&name), png_of(frame)) {
        warn!(%err, file = %name, "saving the window's frame failed");
    } else {
        info!(file = %name, w = frame.width, h = frame.height, "saved the window's frame");
    }
}

#[cfg(test)]
mod tests {
    use super::{earlier, scene_paint, ScenePaint};
    use std::time::{Duration, Instant};

    #[test]
    fn a_fast_world_throttles_window_repaints_but_not_replies() {
        let gap = Duration::from_millis(66);
        assert_eq!(scene_paint(false, None, gap), ScenePaint::Settled, "nothing stale was painted");
        assert_eq!(scene_paint(true, None, gap), ScenePaint::Now, "a first frame waited");
        assert_eq!(
            scene_paint(true, Some(Duration::from_millis(66)), gap),
            ScenePaint::Now,
            "the window waited past the gap it was given"
        );
        assert_eq!(
            scene_paint(true, Some(Duration::from_millis(6)), gap),
            ScenePaint::Due(Duration::from_millis(60)),
            "a stale scene painted twice inside one gap"
        );
    }

    #[test]
    fn a_scheduled_step_is_a_reason_to_wake() {
        // `ControlFlow::Wait` while a step is scheduled would stall playback.
        let due = Instant::now() + Duration::from_millis(200);
        let later = due + Duration::from_millis(50);
        assert_eq!(earlier(None, Some(due)), Some(due), "a pending step was dropped");
        assert_eq!(earlier(Some(due), None), Some(due), "a pending redraw was dropped");
        assert_eq!(earlier(Some(later), Some(due)), Some(due), "the later moment won");
        assert_eq!(earlier::<Instant>(None, None), None, "an idle window has nothing to wake for");
    }
}
