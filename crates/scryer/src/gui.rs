//! A window on the renderer.
//!
//! `--gui` shows each rendered frame with a control panel over it; the window
//! thread owns the Vulkan device and the scene wire runs on a background
//! thread, answering in lockstep as the headless program does.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Context, Error};
use gui_vk::Window as Surface;
use renderer_vk::{Frame, Renderer};
use scene_core::scene::SceneStore;
use tracing::{debug, error, info, warn};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowAttributes, WindowId};

use crate::replay::{self, Steps};
use crate::scene::{self, SceneGpu};
use crate::ui::{self, Camera, Intent, Playback, Status};
use crate::{png_of, Args, Job, Sink, Wire};

/// The window's starting size, in logical points.
const START_SIZE: LogicalSize<u32> = LogicalSize::new(1280, 720);

/// The smallest window that shows something and a panel at once.
const MIN_SIZE: LogicalSize<u32> = LogicalSize::new(320, 240);

/// Shortest gap between two steps of a played recording, in wall-clock time. It
/// is also how long the window waits before it retries a view the scene cannot
/// answer yet.
const STEP_GAP: Duration = Duration::from_millis(200);

/// One window pass longer than this is warned: the world is arriving faster
/// than the window can paint, or the device has stopped answering.
const PASS_WARNING: Duration = Duration::from_millis(500);

/// Open a window and run it until it closes.
///
/// # Errors
///
/// If a recording named on the command line cannot be read, if no display can be
/// reached, or if the device a window presents through does not come up. Closing
/// a window that worked is not an error.
pub fn run(args: &Args) -> Result<(), Error> {
    let setup = Setup::read(args)?;
    let event_loop = EventLoop::new()
        .context("opening a window: this needs a display server and a desktop session")?;
    event_loop.set_control_flow(ControlFlow::Wait);
    // The wake-up handle must be taken before the loop is handed to winit.
    let mut viewer = Viewer::new(setup, event_loop.create_proxy());
    event_loop.run_app(&mut viewer).context("the window event loop ended badly")?;
    // A failure collected while the loop ran is reported here, so a run that
    // stopped showing things exits non-zero.
    viewer.failure.map_or(Ok(()), Err)
}

/// What the window was told to show, settled before it opens.
#[derive(Debug)]
struct Setup {
    /// Where the world connects. Unused while a recording plays.
    bind: String,
    /// Directory of vendored scene assets.
    assets: PathBuf,
    /// `--dump-images`, passed through to the wire's answers.
    dump: Option<PathBuf>,
    /// Where `save frame` writes.
    save_dir: PathBuf,
    /// Whether the limb glow starts on.
    glow: bool,
    /// A recording to play, read once so that any instant of it can be shown.
    steps: Option<Steps>,
}

impl Setup {
    /// Take what the command line named, reading a recording if one was named.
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

    /// The scene the window starts with: a recording's first instant, or an
    /// empty world waiting for a tick.
    fn opening_scene(&self) -> SceneStore {
        let mut store = SceneStore::new();
        if let Some(steps) = &self.steps {
            steps.seek(0, &mut store);
        }
        store
    }

    /// Whether the window is fed by a file or by a world.
    const fn is_recording(&self) -> bool {
        self.steps.is_some()
    }
}

/// The device-side state a window draws with: the renderer, the scene built on
/// it, and the window it presents through.
struct Device {
    renderer: Renderer,
    gpu: SceneGpu,
    catalog: scene_assets::Catalog,
    store: SceneStore,
    window: Window,
    surface: Surface,
}

/// What one pass over the window reported.
struct Shown {
    /// What the panel asked for while it was drawn.
    intent: Intent,
    /// Sim time of the scene that was drawn.
    seconds: Option<f64>,
    /// When the interface next wants a frame, if it asked for one.
    repaint_after: Option<Duration>,
}

/// The window's application state.
struct Viewer {
    setup: Setup,
    /// Everything Vulkan, once the window exists.
    device: Option<Device>,
    /// Jobs from the wire, received on this thread.
    inbox: Option<Receiver<Job>>,
    /// The wire thread, kept so a panic in it is reported rather than lost.
    wire: Option<JoinHandle<()>>,
    /// Why the wire stopped serving, if it has; the panel shows it.
    wire_failure: Option<String>,
    /// When the scene was last painted into the window, to pace the paint.
    last_scene_paint: Option<Instant>,
    /// Wakes the event loop from another thread; taken before winit takes the
    /// loop itself.
    wake: EventLoopProxy<()>,
    /// The camera the window shows.
    camera: Option<i64>,
    /// Whether the limb glow is drawn.
    glow: bool,
    /// Ticks applied since the window opened.
    ticks: u64,
    /// The scene changed since the window was last drawn.
    dirty: bool,
    /// The frame the window is showing, kept so `save frame` writes exactly
    /// what is on screen.
    shown: Option<Frame>,
    /// When the interface next wants a frame, if it asked for one.
    repaint_after: Option<Duration>,
    /// Which record of a recording is shown.
    at: usize,
    /// Whether a recording is stepping on its own.
    playing: bool,
    /// When to take the next step of a playing recording.
    next_step: Option<Instant>,
    /// The window title as last written, so it is rewritten only when it changes.
    title: String,
    /// Why the window stopped, if it stopped for a reason.
    failure: Option<Error>,
}

impl Viewer {
    const fn new(setup: Setup, wake: EventLoopProxy<()>) -> Self {
        let playing = setup.is_recording();
        Self {
            setup,
            device: None,
            inbox: None,
            wire: None,
            wire_failure: None,
            last_scene_paint: None,
            wake,
            camera: None,
            glow: true,
            ticks: 0,
            dirty: true,
            shown: None,
            repaint_after: None,
            at: 0,
            playing,
            next_step: None,
            title: String::new(),
            failure: None,
        }
    }

    /// Bring up the device, the window, and the wire behind it.
    fn open(&mut self, event_loop: &ActiveEventLoop) -> Result<(), Error> {
        // The scene render and the presentation share one device, so a frame
        // reaches the screen as it was rendered.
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

        // The wire runs on its own thread; its sender wakes this loop so no job
        // is missed while the window waits.
        let (jobs, inbox) = mpsc::channel();
        let proxy = self.wake.clone();
        let sink = Sink::waking(jobs, move || {
            let _ = proxy.send_event(());
        });
        // A sender the wire uses to report its own stop to the panel.
        let reported = sink.sender();
        let wire = Wire::new(sink, self.setup.dump.clone());
        self.inbox = Some(inbox);
        if self.setup.is_recording() {
            // A recording is driven from this thread. Dropping the handler hangs
            // up the wire without ever binding it, so a window playing a file
            // cannot collide with a running world.
            drop(wire);
            info!(
                records = self.setup.steps.as_ref().map_or(0, Steps::len),
                "playing a recording in a window"
            );
        } else {
            let bind = self.setup.bind.clone();
            self.wire = Some(spawn_wire(wire, bind, reported)?);
        }
        self.device = Some(Device {
            renderer,
            gpu,
            catalog,
            store: self.setup.opening_scene(),
            window,
            surface,
        });
        Ok(())
    }

    /// Apply everything the wire has sent, answering image requests as they come.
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
                    // The world's own size, always. The window's differently-sized
                    // picture is a separate render, never a resample of this one.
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
                Ok(Job::WireStopped(reason)) => {
                    warn!(%reason, "the window will receive nothing more");
                    // The panel shows this on the next pass; the scene itself is
                    // not marked stale.
                    self.wire_failure = Some(reason);
                }
                Err(TryRecvError::Empty | TryRecvError::Disconnected) => return applied,
            }
            applied += 1;
        }
    }

    /// Draw one frame, then carry out what the panel asked for.
    fn redraw(&mut self, event_loop: &ActiveEventLoop) {
        let pass = Instant::now();
        let applied = self.drain();
        if self.device.is_none() {
            return;
        }
        let shown = match self.draw_once(event_loop) {
            Ok(shown) => shown,
            Err(err) => {
                // A presentation that cannot be recovered ends the window with
                // a non-zero exit.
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
            save_frame(self.shown.as_ref(), self.camera, seconds, &self.setup.save_dir);
        }
        if intent.quit {
            event_loop.exit();
        }
    }

    /// One pass over the device: draw the scene under the panel, draw the panel.
    fn draw_once(&mut self, event_loop: &ActiveEventLoop) -> Result<Shown, Error> {
        // Owned copies of what the panel says: the panel draws while the device
        // is borrowed and cannot borrow the scene it describes.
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
        // A recording's clock is the record it shows, so scrubbing back moves the
        // reading back too.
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
            has_frame: self.shown.is_some(),
            glow: self.glow,
            playback,
            wire_failure: self.wire_failure.as_deref(),
        };
        // A camera the world no longer describes has no view to show; fall back
        // to the first one registered.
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
                // The window's own render, at its own size, once per scene change
                // rather than once per frame.
                self.dirty = false;
                self.last_scene_paint = Some(Instant::now());
                let (width, height) = device.surface.extent();
                // The fallback above guarantees a camera here.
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
                    self.shown = Some(frame.clone());
                    device.surface.set_frame(frame);
                } else {
                    // Not drawable yet: no sun, or the camera's parent has not
                    // been described. Retry shortly and let the panel say there
                    // is no frame.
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
            // Retitling is a round trip to the display server, so only on change.
            device.window.set_title(&title);
            self.title = title;
        }
        // Wake at the sooner of the interface's request and the paint deferral.
        Ok(Shown { intent, seconds, repaint_after: earlier(drawn.repaint_after, deferred) })
    }

    /// Show record `index` of a recording.
    fn seek(&mut self, index: usize) {
        self.at = index;
        if let (Some(steps), Some(device)) = (&self.setup.steps, &mut self.device) {
            steps.seek(index, &mut device.store);
        }
        self.dirty = true;
    }

    /// Whether a playing recording is due for its next step.
    fn step_is_due(&self) -> bool {
        let Some(steps) = &self.setup.steps else { return false };
        self.playing
            && !steps.is_empty()
            && self.at + 1 < steps.len()
            && self.next_step.is_none_or(|due| Instant::now() >= due)
    }

    /// Take one step of the recording.
    fn advance(&mut self) {
        let last = self.setup.steps.as_ref().map_or(0, Steps::len).saturating_sub(1);
        let next = self.at.min(last.saturating_sub(1)) + 1;
        self.seek(next);
        if next >= last {
            // The end of the recording: stop playing; the slider rests on the
            // last record.
            self.playing = false;
            self.next_step = None;
            info!(records = last + 1, "the recording reached its end");
        } else {
            self.next_step = Some(Instant::now() + STEP_GAP);
        }
        debug!(record = self.at, "the recording stepped");
    }

    /// Free the window's Vulkan objects, in the order the device asks for.
    fn close_device(&mut self) {
        let Some(device) = self.device.take() else { return };
        let Device { mut renderer, gpu, catalog: _, store: _, window, surface } = device;
        // The surface's swapchain was made by the device, so it dies first; then
        // the scene's textures; then the device itself, when `renderer` is dropped.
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
            // Waking from a suspend: the window survived, so opening a second one
            // would leak the first one's objects. Ask for a frame instead.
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
        // The interface gets every event first; the application takes only a
        // request to close and a new size.
        let repaint = if let Some(device) = &mut self.device {
            device.surface.on_window_event(&device.window, &event).repaint
        } else {
            false
        };
        // A resize already asks for a frame below, so its own repaint request is
        // not taken as a second one.
        let resized = matches!(event, WindowEvent::Resized(_));
        match event {
            // The close button, and Escape.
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
            // A new size means a new swapchain and a scene drawn at the
            // window's shape.
            WindowEvent::Resized(_) => {
                self.dirty = true;
                self.redraw(event_loop);
            }
            _ => {}
        }
        if repaint && !resized {
            // The interface wants another frame now: an animation, a tooltip
            // fading.
            self.redraw(event_loop);
        }
    }

    fn user_event(&mut self, event_loop: &ActiveEventLoop, _event: ()) {
        // The wire put something in the inbox. Apply it here so the scene changes
        // in exactly one place.
        self.redraw(event_loop);
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.inbox.as_ref().is_some_and(|inbox| inbox.try_recv().is_ok()) {
            // A job landed while this was being decided; the same path that takes
            // the others takes it.
            self.redraw(event_loop);
        } else if self.step_is_due() {
            self.advance();
            self.redraw(event_loop);
        }
        // A scheduled step or an egui animation is a wake-up with a time on it;
        // with nothing owed, `Wait` lets the loop sleep.
        let owed = self.repaint_after.take().map(|delay| Instant::now() + delay);
        event_loop.set_control_flow(
            earlier(owed, self.next_step).map_or(ControlFlow::Wait, ControlFlow::WaitUntil),
        );
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        self.close_device();
        // Dropping the inbox fails the wire's sender, so the world is told, in
        // its own protocol, that there is no renderer any more. The wire thread
        // holds no Vulkan object.
    }
}

/// What the window's title says: the view, and where it comes from.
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

/// Serve the scene wire on a thread of its own.
fn spawn_wire(
    wire: Wire,
    bind: String,
    report: mpsc::Sender<Job>,
) -> Result<JoinHandle<()>, Error> {
    thread::Builder::new()
        .name("scene-wire".into())
        .spawn(move || match tokio::runtime::Builder::new_current_thread().enable_all().build() {
            Ok(runtime) => {
                if let Err(err) = runtime.block_on(viz_wire::serve(&bind, &wire)) {
                    error!(%err, %bind, "the scene wire stopped with an error");
                    // The window outlives the wire, so the panel must report the
                    // loss rather than keep claiming a socket that is gone.
                    let _ = report.send(Job::WireStopped(err.to_string()));
                }
            }
            Err(err) => {
                error!(%err, "no runtime for the scene wire; the world will get no answer");
                let _ = report.send(Job::WireStopped(err.to_string()));
            }
        })
        .context("starting the thread that serves the scene wire")
}

/// Shortest gap between two paints of the scene *in the window*.
const SCENE_GAP: Duration = Duration::from_millis(66);

/// What to do about the window's scene on this trip round the loop.
#[derive(Debug, PartialEq)]
enum ScenePaint {
    /// Paint it.
    Now,
    /// Something is stale and this is how much longer to wait.
    Due(Duration),
    /// Nothing is stale.
    Settled,
}

/// The decision, given what is stale and when the last paint was.
fn scene_paint(dirty: bool, since: Option<Duration>, gap: Duration) -> ScenePaint {
    if !dirty {
        return ScenePaint::Settled;
    }
    match since {
        None => ScenePaint::Now,
        Some(elapsed) if elapsed >= gap => ScenePaint::Now,
        // Exact here: the arm is only reached while `elapsed` is under `gap`.
        Some(elapsed) => ScenePaint::Due(gap.saturating_sub(elapsed)),
    }
}

/// The sooner of two moments, if there are two.
fn earlier<T: Ord>(a: Option<T>, b: Option<T>) -> Option<T> {
    match (a, b) {
        (Some(one), Some(other)) => Some(one.min(other)),
        (one, other) => one.or(other),
    }
}

/// Write what the window shows, named for the instant and camera it came from.
///
/// Failures warn; a failed save never closes the window.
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
    fn a_fast_world_paces_the_windows_paint_not_its_answers() {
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
        // With nothing else pending, `ControlFlow::Wait` must not be chosen while
        // a step is scheduled; the recording would stop on the last drawn frame.
        let due = Instant::now() + Duration::from_millis(200);
        let later = due + Duration::from_millis(50);
        assert_eq!(earlier(None, Some(due)), Some(due), "a pending step was dropped");
        assert_eq!(earlier(Some(due), None), Some(due), "a pending redraw was dropped");
        assert_eq!(earlier(Some(later), Some(due)), Some(due), "the later moment won");
        assert_eq!(earlier::<Instant>(None, None), None, "an idle window has nothing to wake for");
    }
}
