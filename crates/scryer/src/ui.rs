//! The GUI control panel.
//!
//! [`panel`] draws [`Status`] and records clicks into [`Intent`]; it never acts on them.

use std::fmt::Write as _;

/// A camera the operator may look through.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Camera {
    /// Camera identifier, as in `REQUEST_IMAGE_<id>`.
    pub id: i64,
    /// Parent body and resolution.
    pub label: String,
}

/// Playback state of a recording.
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

/// The state the panel displays.
#[derive(Debug, Clone)]
pub struct Status<'a> {
    /// The bind endpoint.
    pub bind: &'a str,
    /// Registered cameras, in registration order.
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
    /// Playback state, when showing a recording.
    pub playback: Option<Playback>,
    /// Why the socket server stopped, if it has.
    pub server_failure: Option<&'a str>,
}

impl Status<'_> {
    /// The first registered camera, shown by default.
    #[must_use]
    pub fn default_camera(&self) -> Option<i64> {
        self.cameras.first().map(|camera| camera.id)
    }

    /// Whether camera `id` is registered.
    #[must_use]
    pub fn has_camera(&self, id: i64) -> bool {
        self.cameras.iter().any(|camera| camera.id == id)
    }
}

/// What the operator requested through the panel.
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
    /// Whether nothing was asked for.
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

/// Status text: the frame source, sim time and tick count.
fn source_line(status: &Status<'_>) -> String {
    let mut text = match (status.playback, status.server_failure) {
        (Some(_), _) => "playing a recording".to_owned(),
        (_, Some(reason)) => format!("the viz server stopped: {reason}"),
        (_, None) => format!("listening on {}", status.bind),
    };
    let _ = write!(text, "\nsim {}   tick {}", clock(status.sim_seconds), status.ticks);
    if !status.has_frame {
        let _ = write!(text, "\nno frame yet: nothing has been rendered");
    }
    text
}

/// Format elapsed sim time as `hh:mm:ss.mmm`, or a dash for `None`.
#[must_use]
pub fn clock(seconds: Option<f64>) -> String {
    let Some(seconds) = seconds else { return "—".to_owned() };
    let sign = if seconds < 0.0 { "-" } else { "" };
    let magnitude = seconds.abs();
    let whole = magnitude.trunc();
    let millis = ((magnitude - whole) * 1000.0).round() as u64;
    let whole = whole as u64;
    let (hours, rest) = (whole / 3600, whole % 3600);
    let (minutes, secs) = (rest / 60, rest % 60);
    // A rounded-up millisecond can read 1000; carry it into the seconds field.
    let (millis, carry) = if millis == 1000 { (0, 1) } else { (millis, 0) };
    let total = whole + carry;
    let (hours, rest) = if carry > 0 { (total / 3600, total % 3600) } else { (hours, rest) };
    let (minutes, secs) = if carry > 0 { (rest / 60, rest % 60) } else { (minutes, secs) };
    format!("{sign}{hours:02}:{minutes:02}:{secs:02}.{millis:03}")
}

/// One selectable row per registered camera.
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

/// Record slider and play/pause button.
fn playback_controls(ui: &mut egui::Ui, playback: &Playback, intent: &mut Intent) {
    if playback.steps == 0 {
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
        ui.label(format!(
            "{} unreadable record{} skipped",
            playback.faults,
            if playback.faults == 1 { "" } else { "s" }
        ));
    }
}

/// A camera's panel label: identifier, parent body and resolution.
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

    /// Draw the panel once and return what it requested.
    fn run(status: &Status<'_>) -> Intent {
        let ctx = egui::Context::default();
        let mut intent = Intent::default();
        let mut output =
            ctx.run_pass(egui::RawInput::default(), |ctx| panel(ctx, status, &mut intent));
        assert!(
            !output.shapes.is_empty(),
            "the panel drew nothing, so a window would show only the frame"
        );
        // The font atlas needs a device to upload to; there is none here.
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
            server_failure: None,
        }
    }

    #[test]
    fn a_panel_nobody_touches_asks_for_nothing() {
        let intent = run(&status());
        assert_eq!(intent, Intent::default(), "an untouched panel asked for something");
        assert!(intent.is_empty());
    }

    #[test]
    fn before_the_first_frame_the_panel_shows_the_bind_address() {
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
        assert!(!text.contains("5556"), "a window without a server names a port: {text}");
    }

    #[test]
    fn a_stopped_server_is_not_shown_as_listening() {
        let mut status = status();
        let text = source_line(&status);
        assert!(text.contains("listening"), "a live server is not announced: {text}");
        status.server_failure = Some("invalid bind address \"tcp://127.0.0.1:5556\"");
        let text = source_line(&status);
        assert!(text.contains("stopped"), "a stopped server reads as live: {text}");
        assert!(!text.contains("listening"), "the panel claims a socket it lost: {text}");
        assert!(
            text.contains("invalid bind address"),
            "the reason an operator needs is not shown: {text}"
        );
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
        let mut status = status();
        status.playback = Some(Playback { steps: 0, at: 0, playing: false, faults: 4 });
        assert_eq!(run(&status), Intent::default(), "an empty recording asked to seek");
    }
}
