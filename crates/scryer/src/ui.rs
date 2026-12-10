//! What the window's panel says, and what a click on it means.
//!
//! The panel is kept apart from the window on purpose. Everything here is data
//! in, data out: [`Status`] is what the world looks like now, [`Intent`] is what
//! the operator asked for, and [`panel`] is the drawing. The consequence is that
//! the parts with a right answer — how a sim time is written, which cameras are
//! offered, what a click sets — are testable without a display, a Vulkan device,
//! or a world.
//!
//! The panel reports; it does not act. A control records a wish in [`Intent`]
//! and the application carries it out, which is what keeps an interface from
//! reaching into a renderer.

use std::fmt::Write as _;

/// A camera the operator may look through.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Camera {
    /// Wire identifier, echoed in `REQUEST_IMAGE_<id>`.
    pub id: i64,
    /// Short description: what the camera is attached to, at what size.
    pub label: String,
}

/// A recorded flight, as far as the panel is concerned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Playback {
    /// How many readable records the file holds.
    pub steps: usize,
    /// Which record the window is showing. Never past `steps`.
    pub at: usize,
    /// Whether the recording is advancing on its own.
    pub playing: bool,
    /// Records the reader refused, total.
    pub faults: u64,
}

/// What the panel is told about the world before it draws.
#[derive(Debug, Clone)]
pub struct Status<'a> {
    /// What the renderer listens to, for the line that says so.
    pub bind: &'a str,
    /// Every camera the world has registered, in the order it registered them.
    pub cameras: Vec<Camera>,
    /// The camera the window is showing.
    pub camera: Option<i64>,
    /// Sim time of the last tick, or `None` before the first one.
    pub sim_seconds: Option<f64>,
    /// Ticks received since the window opened.
    pub ticks: u64,
    /// Whether the window has anything rendered to show.
    pub has_frame: bool,
    /// Whether the limb glow is drawn.
    pub glow: bool,
    /// The recording, when the window is playing a file instead of a live world.
    pub playback: Option<Playback>,
    /// Why the wire stopped serving, when it has. Nothing new can reach the
    /// window after this, whatever the panel said when it opened.
    pub wire_failure: Option<&'a str>,
}

impl Status<'_> {
    /// The camera to show at first, and whenever the shown one goes away: the
    /// first the world registered.
    ///
    /// A window that kept showing a camera the world stopped describing would
    /// draw nothing, and the reason would be invisible.
    #[must_use]
    pub fn default_camera(&self) -> Option<i64> {
        self.cameras.first().map(|camera| camera.id)
    }

    /// Whether `id` is one the world currently describes.
    #[must_use]
    pub fn has_camera(&self, id: i64) -> bool {
        self.cameras.iter().any(|camera| camera.id == id)
    }
}

/// What the operator asked the panel for. Every field is a wish, not an act.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Intent {
    /// Show this camera instead.
    pub camera: Option<i64>,
    /// Turn the limb glow on or off.
    pub glow: Option<bool>,
    /// Write the frame the window is showing into a file.
    pub save: bool,
    /// Close the window.
    pub quit: bool,
    /// Show this record of the recording.
    pub seek: Option<usize>,
    /// Advance the recording, or stop advancing it.
    pub playing: Option<bool>,
}

impl Intent {
    /// Whether nothing was asked for. An empty intent is the ordinary frame:
    /// the panel drew itself and changed nothing else.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.camera.is_none()
            && self.glow.is_none()
            && !self.save
            && !self.quit
            && self.seek.is_none()
            && self.playing.is_none()
    }
}

/// Draw the panel into `ctx`, collecting what the operator asked for.
///
/// One small window in the corner: the picture is the subject and the panel is a
/// label on it, so it takes no more room than the facts need.
pub fn panel(ctx: &egui::Context, status: &Status<'_>, intent: &mut Intent) {
    egui::Window::new("scryer").default_pos([12.0, 12.0]).resizable(false).show(ctx, |ui| {
        ui.label(source_line(status));
        if let Some(playback) = status.playback {
            playback_controls(ui, &playback, intent);
        }
        ui.separator();
        camera_choices(ui, status, intent);
        ui.separator();
        let mut glow = status.glow;
        if ui
            .checkbox(&mut glow, "limb glow")
            .on_hover_text("the air glow at a planet's edge; the world can ask for it too")
            .changed()
        {
            intent.glow = Some(glow);
        }
        ui.horizontal(|ui| {
            if ui
                .button("save frame")
                .on_hover_text("write what the window shows as a PNG")
                .clicked()
            {
                intent.save = true;
            }
            if ui.button("quit").clicked() {
                intent.quit = true;
            }
        });
    });
}

/// The line that says what the window is fed by, and what it has been fed.
fn source_line(status: &Status<'_>) -> String {
    let mut text = match (status.playback, status.wire_failure) {
        (Some(_), _) => "playing a recording".to_owned(),
        (_, Some(reason)) => format!("the scene wire stopped: {reason}"),
        (_, None) => format!("listening on {}", status.bind),
    };
    let _ = write!(text, "\nsim {}   tick {}", clock(status.sim_seconds), status.ticks);
    if !status.has_frame {
        // The window is open and there is nothing to draw. Say so: black on
        // screen leaves an operator guessing whether the world is missing or the
        // renderer is broken, and those want different fixes.
        let _ = write!(text, "\nno frame yet: nothing has been rendered");
    }
    text
}

/// Sim time as a clock reading: `hh:mm:ss.mmm` of elapsed sim time.
///
/// `None` is a world that has not ticked yet, which is drawn as a dash rather
/// than as zero: zero seconds is a real instant and an operator should not have
/// to tell it apart from nothing at all.
#[must_use]
pub fn clock(seconds: Option<f64>) -> String {
    let Some(seconds) = seconds else { return "—".to_owned() };
    // Elapsed sim time, normally a positive count of seconds. A negative one
    // would mean a world that went backwards, so the sign is printed rather
    // than hidden.
    let sign = if seconds < 0.0 { "-" } else { "" };
    let magnitude = seconds.abs();
    let whole = magnitude.trunc();
    let millis = ((magnitude - whole) * 1000.0).round() as u64;
    let whole = whole as u64;
    let (hours, rest) = (whole / 3600, whole % 3600);
    let (minutes, secs) = (rest / 60, rest % 60);
    // A rounded-up millisecond can read 1000; a carry into the seconds field is
    // what a clock would do, and the alternative is a line that cannot exist.
    let (millis, carry) = if millis == 1000 { (0, 1) } else { (millis, 0) };
    let total = whole + carry;
    let (hours, rest) = if carry > 0 { (total / 3600, total % 3600) } else { (hours, rest) };
    let (minutes, secs) = if carry > 0 { (rest / 60, rest % 60) } else { (minutes, secs) };
    format!("{sign}{hours:02}:{minutes:02}:{secs:02}.{millis:03}")
}

/// The camera list: one selectable row per camera the world has named.
fn camera_choices(ui: &mut egui::Ui, status: &Status<'_>, intent: &mut Intent) {
    if status.cameras.is_empty() {
        ui.label("no camera registered yet");
        return;
    }
    for camera in &status.cameras {
        let shown = status.camera == Some(camera.id);
        if ui
            .selectable_label(shown, &camera.label)
            .on_hover_text("the window shows this camera's view")
            .clicked()
            && !shown
        {
            intent.camera = Some(camera.id);
        }
    }
}

/// A slider over a recording, with the transport beside it.
fn playback_controls(ui: &mut egui::Ui, playback: &Playback, intent: &mut Intent) {
    if playback.steps == 0 {
        // No range to drag. A slider from 0 to 0 would imply a flight of one
        // instant, which is not what an unreadable file is.
        ui.label("the recording holds no readable records");
    } else {
        let last = playback.steps - 1;
        let mut at = playback.at.min(last);
        if ui.add(egui::Slider::new(&mut at, 0..=last).text("record").integer()).changed() {
            intent.seek = Some(at);
        }
        let label = if playback.playing { "pause" } else { "play" };
        if ui.button(label).clicked() {
            intent.playing = Some(!playback.playing);
        }
    }
    if playback.faults > 0 {
        // The reader counted these. A window that skipped them silently would
        // show a flight with holes in it and no hint that anything was missing.
        ui.label(format!(
            "{} unreadable record{} skipped",
            playback.faults,
            if playback.faults == 1 { "" } else { "s" }
        ));
    }
}

/// A camera's label: identifier, what it is bolted to, and its own size.
#[must_use]
pub fn camera_label(camera: &scene_core::camera::CameraConfig) -> String {
    let parent = if camera.parent_name.is_empty() { "no parent" } else { &camera.parent_name };
    format!(
        "cam {} · {} · {}×{}",
        camera.camera_id, parent, camera.resolution[0], camera.resolution[1]
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A panel with nothing in it still has to draw: the operator needs to see
    /// that the window is alive and what it is waiting for.
    fn run(status: &Status<'_>) -> Intent {
        let ctx = egui::Context::default();
        let mut intent = Intent::default();
        let mut output =
            ctx.run_pass(egui::RawInput::default(), |ctx| panel(ctx, status, &mut intent));
        assert!(
            !output.shapes.is_empty(),
            "the panel drew nothing, so a window would show only the frame"
        );
        // The pass asks for its font atlas to be uploaded. A window uploads it; a
        // test has no device to upload to, and the delta refuses to be dropped
        // with work still in it.
        output.textures_delta.clear();
        intent
    }

    fn status<'a>() -> Status<'a> {
        Status {
            bind: "tcp://127.0.0.1:5556",
            cameras: Vec::new(),
            camera: None,
            sim_seconds: None,
            ticks: 0,
            has_frame: false,
            glow: true,
            playback: None,
            wire_failure: None,
        }
    }

    #[test]
    fn a_panel_nobody_touches_asks_for_nothing() {
        let intent = run(&status());
        assert_eq!(intent, Intent::default(), "an untouched panel asked for something");
        assert!(intent.is_empty());
    }

    #[test]
    fn a_world_that_has_not_spoken_is_named_on_the_panel() {
        // The line an operator reads first. It has to say where the world should
        // come from, and that nothing has arrived — otherwise a black window is
        // an ambiguity between a stopped world and a broken renderer.
        let text = source_line(&status());
        assert!(text.contains("tcp://127.0.0.1:5556"), "the bind address is missing: {text}");
        assert!(text.contains("no frame yet"), "the empty state is not said: {text}");
    }

    #[test]
    fn a_recording_says_it_is_a_recording() {
        let mut status = status();
        status.playback = Some(Playback { steps: 3, at: 1, playing: false, faults: 0 });
        status.has_frame = true;
        let text = source_line(&status);
        assert!(text.contains("recording"), "a file does not say so: {text}");
        assert!(!text.contains("5556"), "a window with no wire names a wire: {text}");
    }

    #[test]
    fn a_stopped_wire_does_not_claim_to_be_listening() {
        // The window outlives its wire when the socket cannot be bound: the port
        // is taken, or the address is not one. Saying "listening" then would send
        // an operator looking for a world that was never going to arrive.
        let mut status = status();
        let text = source_line(&status);
        assert!(text.contains("listening"), "a live wire is not announced: {text}");
        status.wire_failure = Some("invalid bind address \"tcp://127.0.0.1:5556\"");
        let text = source_line(&status);
        assert!(text.contains("stopped"), "a dead wire still reads as live: {text}");
        assert!(!text.contains("listening"), "the panel claims a socket it lost: {text}");
        assert!(
            text.contains("invalid bind address"),
            "the reason an operator needs is not shown: {text}"
        );
        // A recording has no wire to lose.
        status.playback = Some(Playback { steps: 10, at: 1, playing: false, faults: 0 });
        let text = source_line(&status);
        assert!(text.contains("recording"), "a file stopped being named: {text}");
    }

    #[test]
    fn sim_time_reads_as_a_clock() {
        assert_eq!(clock(None), "—", "a world that has not ticked has no clock reading");
        assert_eq!(clock(Some(0.0)), "00:00:00.000");
        assert_eq!(clock(Some(61.5)), "00:01:01.500");
        assert_eq!(clock(Some(3_661.25)), "01:01:01.250");
        assert_eq!(clock(Some(-5.0)), "-00:00:05.000", "a world running backwards");
        // Rounding 999.6 ms up must not print a field of 1000.
        assert_eq!(clock(Some(5.999_996)), "00:00:06.000", "the fraction carried into seconds");
    }

    #[test]
    fn the_first_camera_the_world_names_is_the_one_shown() {
        let mut status = status();
        assert_eq!(status.default_camera(), None, "a world with no cameras has a view");
        status.cameras =
            vec![Camera { id: 7, label: "cam 7".into() }, Camera { id: 2, label: "cam 2".into() }];
        assert_eq!(status.default_camera(), Some(7), "the registration order was not kept");
        assert!(status.has_camera(2));
        assert!(!status.has_camera(9), "an unregistered camera reads as registered");
    }

    #[test]
    fn an_empty_recording_offers_no_range_to_drag() {
        // The slider is the only way to seek, so with no records the panel must
        // say the file is empty rather than show a control with one position.
        let mut status = status();
        status.playback = Some(Playback { steps: 0, at: 0, playing: false, faults: 4 });
        assert_eq!(run(&status), Intent::default(), "an empty recording asked to seek");
    }
}
