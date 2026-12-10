//! A window on the renderer.
//!
//! `--gui` opens a window that shows what the renderer is drawing and answers a
//! small panel over it. It exists because a headless renderer asks a person to
//! judge its output from files; this is the same code path with the files
//! omitted, which is what makes it worth having.
//!
//! The arrangement is the headless one, turned around. Without a window the
//! Vulkan device lives on a thread of its own and the wire runs on the main one.
//! A window cannot share that: winit wants the event loop and the device on the
//! same thread, and ash will not let a device cross one. So the window takes the
//! device and the wire moves to a background thread, where it answers exactly as
//! before — including blocking until the frame it asked for exists, which is what
//! the world's lockstep protocol asks for.
//!
//! ```text
//! world ──wire──► background thread ──jobs──► window thread
//!                       ▲                          │
//!                       └────── the frame ─────────┘
//! ```
//!
//! Three rules keep the window honest:
//!
//! - **What the window shows is a render, not a picture of one.** Each window
//!   frame is drawn at the window's own size through the same scene path a wire
//!   request uses. The image the world receives is drawn at the size the world
//!   asked for. Neither is a scaled copy of the other, so a small window cannot
//!   degrade a saved image and a large one cannot flatter it.
//! - **The panel asks; the application acts.** [`ui`] is that boundary. Nothing
//!   here interprets a widget beyond carrying out what it said.
//! - **Idle costs nothing.** The event loop waits until a tick arrives, a widget
//!   animates, or a recording's next step is due.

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

/// The window's starting size, in logical points: room for a spacecraft with the
/// panel beside it rather than over it.
const START_SIZE: LogicalSize<u32> = LogicalSize::new(1280, 720);

/// The smallest window that still shows something and a panel at once.
const MIN_SIZE: LogicalSize<u32> = LogicalSize::new(320, 240);

/// Shortest gap between two steps of a played recording, in wall-clock time. It
/// is also how long the window waits before it retries a view the scene cannot
/// answer yet.
const STEP_GAP: Duration = Duration::from_millis(200);

/// Longer than any honest frame, shorter than what a display server calls a hang.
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
    // Nothing is redrawn until there is a reason. A window that repainted
    // continuously would burn a GPU to show the same picture.
    event_loop.set_control_flow(ControlFlow::Wait);
    // The wake-up handle has to be taken before the loop is handed to winit.
    let mut viewer = Viewer::new(setup, event_loop.create_proxy());
    event_loop.run_app(&mut viewer).context("the window event loop ended badly")?;
    // A failure collected while the loop ran is reported now, so a headed run
    // that stopped showing things exits non-zero for the reason it stopped.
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
    /// A recording to play instead of a live world, read once so that any
    /// instant of it can be shown.
    steps: Option<Steps>,
}

impl Setup {
    /// Take what the command line named, reading a recording if one was named.
    ///
    /// A file that cannot be read says so here, before a window appears: an empty
    /// window with a message in it is a worse first impression than a refusal.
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
            // A recording already has a place its frames go; a live world's saved
            // frames have no better home than the directory the operator was in.
            save_dir: args
                .replay
                .as_ref()
                .map_or_else(|| PathBuf::from("."), |_| args.out_dir.clone()),
            glow: !args.no_glow,
            steps,
        })
    }

    /// The scene the window starts with: a recording's first instant, or an empty
    /// world waiting for a tick.
    fn opening_scene(&self) -> SceneStore {
        let mut store = SceneStore::new();
        if let Some(steps) = &self.steps {
            steps.seek(0, &mut store);
        }
        store
    }

    /// Whether the window is fed by a file rather than a world.
    const fn is_recording(&self) -> bool {
        self.steps.is_some()
    }
}

/// The device-side state a window draws with: the renderer, the scene built on
/// it, and the window it presents through.
///
/// These live together because every window frame is made of all of them, and
/// because they must die in order — the surface first, since its swapchain
/// belongs to the device, then the scene's textures, then the device itself.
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
    /// Jobs from the wire. The receiver stays on this thread; the sender is in
    /// the wire thread's hands.
    inbox: Option<Receiver<Job>>,
    /// The wire thread, kept so that a panic in it is reported rather than lost.
    wire: Option<JoinHandle<()>>,
    /// Why the wire stopped serving, if it has. The panel says so rather than
    /// going on describing a socket the process no longer holds.
    wire_failure: Option<String>,
    /// When the scene was last painted into the window, to pace the paint.
    last_scene_paint: Option<Instant>,
    /// Wakes the event loop from another thread. Taken from the loop before winit
    /// takes the loop itself, and cloned into the wire's sender.
    wake: EventLoopProxy<()>,
    /// Jobs arrive on this thread; the handle to send them is the wire's.
    /// The camera the window shows.
    camera: Option<i64>,
    /// Whether the limb glow is drawn.
    glow: bool,
    /// Ticks applied since the window opened.
    ticks: u64,
    /// The scene changed since the window was last drawn.
    dirty: bool,
    /// The frame the window is showing, kept so that `save frame` writes exactly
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
    /// Why the window stopped, when it stopped for a reason.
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
        // The renderer is opened with whatever window-surface extensions this
        // machine offers, so the scene render and the presentation share one
        // device: no second Vulkan instance, no cross-device handoff, and a frame
        // that reaches the screen as it was rendered.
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

        // The wire goes to a thread of its own. Its sender wakes this loop, so a
        // tick or an image request cannot be missed while the window waits.
        let (jobs, inbox) = mpsc::channel();
        let proxy = self.wake.clone();
        let sink = Sink::waking(jobs, move || {
            let _ = proxy.send_event(());
        });
        // The wire's own end of the inbox, kept so that a wire which stops can
        // say so here rather than only in the log nobody is watching.
        let reported = sink.sender();
        let wire = Wire::new(sink, self.setup.dump.clone());
        self.inbox = Some(inbox);
        if self.setup.is_recording() {
            // A recording is driven from this thread: no world, no socket, and no
            // second reader — the file was read once, before the window opened.
            // Dropping the handler hangs up the wire without ever binding it, so a
            // window playing a file cannot collide with a running world.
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
    ///
    /// Jobs are applied in arrival order and none twice, which is what makes a
    /// tick's effect on the next frame deterministic — the same law the headless
    /// loop follows, where the device thread reads the same channel.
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
                    // A frame the world saw is a frame worth showing it too.
                    self.dirty |= frame.is_some();
                    if reply.send(frame).is_err() {
                        warn!("the world hung up before the frame was delivered");
                    }
                }
                Ok(Job::WireStopped(reason)) => {
                    warn!(%reason, "the window will receive nothing more");
                    // The panel says so on the next pass. Nothing about the scene
                    // has changed, so nothing is marked stale by it.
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
                // A presentation that cannot be recovered is not something a
                // person can watch through: say what failed and stop, with a
                // non-zero exit for whatever was driving the run.
                self.failure = Some(err.context("showing a frame in the window"));
                event_loop.exit();
                return;
            }
        };
        // A pass this long is not a slow frame but a world arriving faster than a
        // window can be painted, or a device that has stopped answering. Both are
        // worth one line, and both are invisible from outside the process.
        let took = pass.elapsed();
        if took > PASS_WARNING {
            warn!(?took, applied, "the window spent a long time in one pass");
        }
        self.repaint_after = shown.repaint_after;
        let Shown { intent, seconds, .. } = shown;
        if intent.is_empty() {
            // The ordinary frame: the panel drew itself and nobody asked anything.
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
    ///
    /// Split out of [`redraw`](Self::redraw) because it is where the device is
    /// borrowed, and a wish collected inside that borrow cannot be acted on until
    /// the borrow ends — hence [`Shown`].
    fn draw_once(&mut self, event_loop: &ActiveEventLoop) -> Result<Shown, Error> {
        // What the panel will say, in owned form: the panel is drawn while the
        // device is borrowed, so it cannot borrow the scene it describes.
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
        // A recording's clock is the record it is showing, not whatever the last
        // applied message said: scrubbing back must move the reading back too.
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
        // A camera the world no longer describes has no view to show, so fall back
        // to the first one it named — the choice the window made at the start.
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
                // The window's own render, at the window's own size, through the same
                // scene function a wire request goes through. Not once per shown image
                // but once per change: repainting a scene that has not moved should not
                // spend a render.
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
                    // The scene is not drawable yet: no sun, or a camera whose
                    // parent has not been described. Ask again shortly rather than
                    // sleep until the next event, and let the panel say there is no
                    // frame — the truth, rather than black with no explanation.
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
        // Whatever egui wants next, and whatever the paint is waiting for: the
        // sooner of the two is when this loop has to be back.
        Ok(Shown { intent, seconds, repaint_after: earlier(drawn.repaint_after, deferred) })
    }

    /// Show record `index` of a recording.
    ///
    /// The scene is rebuilt from the first record to here, which is what a forward
    /// pass would have left; see [`Steps::seek`] for why that is the only honest
    /// way to go backwards.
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
            // The end of the flight: the panel's button becomes play again and the
            // slider rests on the last record.
            self.playing = false;
            self.next_step = None;
            info!(records = last + 1, "the recording reached its end");
        } else {
            self.next_step = Some(Instant::now() + STEP_GAP);
        }
        // Worth a line even though it happens many times a second: a window that
        // stops mid-flight is the failure worth having in a log, and the count is
        // what says whether the loop is still stepping or only still present.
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
        // Everything else goes to the interface first: a click that lands on the
        // panel is the panel's. What this application takes from the window is a
        // request to close, and a new size.
        let repaint = if let Some(device) = &mut self.device {
            device.surface.on_window_event(&device.window, &event).repaint
        } else {
            false
        };
        // A resize already asks for a frame below, so its own repaint request is
        // not taken as a second one.
        let resized = matches!(event, WindowEvent::Resized(_));
        match event {
            // The close button, and Escape, which is how a control room leaves a
            // view it is only looking through.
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
            // A new size is a new swapchain and a new render: the surface notices
            // the extent has changed and the scene is drawn at the window's shape.
            WindowEvent::Resized(_) => {
                self.dirty = true;
                self.redraw(event_loop);
            }
            _ => {}
        }
        if repaint && !resized {
            // The interface wants another frame now — an animation, a tooltip
            // fading. `draw_once` will ask for it, so route through a redraw.
            self.redraw(event_loop);
        }
    }

    fn user_event(&mut self, event_loop: &ActiveEventLoop, _event: ()) {
        // The wire put something in the inbox. It is applied here rather than in
        // `about_to_wait` so that one place is where the scene ever changes.
        self.redraw(event_loop);
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.inbox.as_ref().is_some_and(|inbox| inbox.try_recv().is_ok()) {
            // A job landed while this was being decided. Ask for a frame; the path
            // that takes the others will take this one too.
            self.redraw(event_loop);
        } else if self.step_is_due() {
            self.advance();
            self.redraw(event_loop);
        }
        // The decision that keeps a played recording moving. With nothing owed,
        // `Wait` lets the loop sleep until a person touches the window; a step
        // that is merely later is a debt with a time on it, and so is an
        // animation egui asked to keep going.
        let owed = self.repaint_after.take().map(|delay| Instant::now() + delay);
        event_loop.set_control_flow(
            earlier(owed, self.next_step).map_or(ControlFlow::Wait, ControlFlow::WaitUntil),
        );
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        self.close_device();
        // The inbox goes when `self` is dropped, so the wire's sender starts to
        // fail and the world is told, in its own protocol, that there is no
        // renderer any more. Its thread stays in its own accept loop until the
        // process ends; it holds no Vulkan object, so nothing outlives a device.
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
///
/// `viz_wire::serve` is a `tokio` future and the window thread is a winit event
/// loop, which cannot also be a runtime. The wire therefore gets a current-thread
/// runtime in a background thread. It answers exactly as the headless program
/// does, including blocking until the window has rendered the frame it asked for:
/// the world is in lockstep and expects no less.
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
                    // The window outlives the wire, so the window has to say so: a
                    // panel that goes on claiming a socket the process lost is
                    // worse than no panel, because an operator believes it.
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
///
/// A world sends a scene message every step it takes, and every one of them makes
/// the window's view stale. Painting each one spends the loop on pictures nobody
/// can see between one and the next, and a fast world then starves the window of
/// its own events — which is how a display server decides an application has
/// stopped. The world's image requests keep their own answer: those are rendered
/// as they arrive, at the size asked for.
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
///
/// Split out because this is the whole of what keeps a played recording moving: a
/// window needs a display server to get it wrong, and this needs nothing.
fn earlier<T: Ord>(a: Option<T>, b: Option<T>) -> Option<T> {
    match (a, b) {
        (Some(one), Some(other)) => Some(one.min(other)),
        (one, other) => one.or(other),
    }
}

/// Write what the window shows, named for the instant and camera it came from.
///
/// Failures warn rather than fail the window: a full disk should not close a view
/// someone is looking at.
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
        // The stall this guards: nothing else pending, `ControlFlow::Wait`, and the
        // recording sleeps with the loop parked on the last frame it drew.
        let due = Instant::now() + Duration::from_millis(200);
        let later = due + Duration::from_millis(50);
        assert_eq!(earlier(None, Some(due)), Some(due), "a pending step was dropped");
        assert_eq!(earlier(Some(due), None), Some(due), "a pending redraw was dropped");
        assert_eq!(earlier(Some(later), Some(due)), Some(due), "the later moment won");
        assert_eq!(earlier::<Instant>(None, None), None, "an idle window has nothing to wake for");
    }
}
