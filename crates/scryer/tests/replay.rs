//! Playing back a recorded Basilisk flight, end to end through the binary.
//!
//! The fixture at `tests/fixtures/camera_record_20s.bin` is a scene file written
//! by Basilisk 2.12.2's own file mode — its sidecar names the scenario, the
//! version and the yard stamp. It is 115 KB of scene messages: nothing here boots
//! a simulation, and nothing here is compared against another renderer's output.
//!
//! Two kinds of check run. The report path needs no graphics device at all, so it
//! gates anywhere. The frame path needs one: without it the tests say `SKIP` in
//! their output rather than quietly passing.
//!
//! What a frame is held to is a physical fact with an independent source — the
//! recording's own `512x512` resolution, and a planet that must occupy pixels
//! because 6371 km of rock at 25 000 km through a 50 deg eye is not invisible. No
//! image is graded, and no golden picture is committed.

use std::path::{Path, PathBuf};
use std::process::Command;

use image::ImageReader;

/// The recorded flight, and the `--assets` directory it needs.
fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("camera_record_20s.bin")
}

fn assets() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets")
}

/// A scratch directory under `target/`, emptied first so a stale frame from a
/// previous run cannot answer for the one under test.
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    if dir.exists() {
        std::fs::remove_dir_all(&dir).expect("the scratch directory is ours to clear");
    }
    dir
}

/// Run the renderer with these arguments.
fn scryer(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_scryer"))
        .args(args)
        .output()
        .expect("the binary under test was just built")
}

/// Whether this machine can actually draw. Absent a device, the frame tests say
/// so out loud instead of pretending to have checked something.
fn can_render() -> bool {
    match renderer_vk::Renderer::new() {
        Ok(_) => true,
        Err(err) => {
            eprintln!("SKIP: no Vulkan device available to this test: {err}");
            false
        }
    }
}

#[test]
fn a_recorded_flight_reports_what_it_holds() {
    let out = scryer(&["--replay", fixture().to_str().unwrap(), "--list"]);
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "reading a real recording must succeed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    // The numbers below are properties of the committed file, checked against its
    // sidecar; if Basilisk's writer ever changes what it puts in a recording,
    // this is where we find out.
    assert!(text.contains("records: 200 kept, 0 refused"), "{text}");
    assert!(text.contains("sim time: 0.100000 .. 20.000000 s"), "{text}");
    assert!(text.contains("cameras: 1"), "{text}");
    assert!(text.contains("camera parents: chief"), "{text}");
    assert!(text.contains("camera resolution: 512x512"), "{text}");
    assert!(text.contains("spacecraft: chief"), "{text}");
    assert!(text.contains("bodies: earth"), "{text}");
}

#[test]
fn a_file_that_is_not_a_recording_is_refused() {
    // The negative control for the report path: a file with no scene message in
    // it must not be reported as a flight. Written here so the test cannot pass
    // because a fixture happened to exist.
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("not-a-recording.bin");
    std::fs::write(&path, vec![0xa5u8; 4096]).expect("writing the control file");
    let out = scryer(&["--replay", path.to_str().unwrap(), "--list"]);
    assert!(
        !out.status.success(),
        "junk must not read as a flight: {}",
        String::from_utf8_lossy(&out.stdout)
    );
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("no readable scene message"),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn a_truncated_recording_is_reported_as_damaged_not_lost() {
    // A world killed mid-write leaves a record whose declared bytes never came.
    // Everything written before the cut is still a scene, and the damage is said.
    let bytes = std::fs::read(fixture()).expect("the committed recording is part of the test");
    let cut = bytes.len() / 2;
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("truncated.bin");
    std::fs::write(&path, &bytes[..cut]).expect("writing the truncated copy");
    let out = scryer(&["--replay", path.to_str().unwrap(), "--list"]);
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "the readable half of a flight is still readable: {text}");
    let kept: u64 = text
        .lines()
        .find_map(|line| line.strip_prefix("records: "))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|head| head.parse().ok())
        .unwrap_or_else(|| panic!("no record count reported: {text}"));
    assert!(kept > 0 && kept < 200, "expected a partial read, got {kept} of 200: {text}");
    assert!(text.contains("refused"), "the cut must be reported: {text}");
}

#[test]
fn playing_a_flight_writes_its_camera_frames() {
    if !can_render() {
        return;
    }
    let out_dir = scratch("frames");
    let fixture = fixture().to_str().unwrap().to_owned();
    let dir = out_dir.to_str().unwrap().to_owned();
    let assets = assets().to_str().unwrap().to_owned();
    let out =
        scryer(&["--replay", &fixture, "--assets", &assets, "--every", "100", "--out-dir", &dir]);
    assert!(out.status.success(), "playback failed: {}", String::from_utf8_lossy(&out.stderr));
    let mut frames: Vec<PathBuf> = std::fs::read_dir(&out_dir)
        .expect("the output directory was created")
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .collect();
    frames.sort();
    assert_eq!(frames.len(), 2, "200 records at every 100th is two frames: {frames:?}");
    for frame in &frames {
        let name = frame.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        assert!(name.starts_with("cam1-"), "the camera id belongs in the name: {name}");
        let image = (|| -> Result<image::DynamicImage, image::ImageError> {
            ImageReader::open(frame)?.decode()
        })()
        .unwrap_or_else(|err| panic!("{name} is not a readable image: {err}"));
        // The size comes from the recording's own camera configuration, not from
        // anything this test assumes about renderers.
        assert_eq!((image.width(), image.height()), (512, 512), "{name}");
        let grey = image.to_luma8();
        let pixels = grey.as_raw();
        let brightest = *pixels.iter().max().unwrap_or(&0);
        let lit = pixels.iter().filter(|p| **p > 40).count();
        let fraction = lit as f64 / pixels.len() as f64;
        assert!(brightest >= 120, "{name}: the brightest pixel is {brightest}, so nothing was lit");
        assert!(
            (0.01..=0.5).contains(&fraction),
            "{name}: {lit} pixels above the sky threshold is {fraction:.3} of the frame, which \
             is not a planet-sized target"
        );
    }
}

#[test]
fn a_camera_the_flight_never_configured_is_refused() {
    let fixture = fixture().to_str().unwrap().to_owned();
    let dir = scratch("absent-camera").to_str().unwrap().to_owned();
    let out = scryer(&["--replay", &fixture, "--camera", "7", "--out-dir", &dir]);
    assert!(!out.status.success(), "camera 7 was never in the recording");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("camera 7 is not in this recording"), "{err}");
    assert!(err.contains("configures 1"), "the refusal should name what is there: {err}");
}

#[test]
fn a_time_past_the_end_of_the_flight_is_refused() {
    let fixture = fixture().to_str().unwrap().to_owned();
    let dir = scratch("past-the-end").to_str().unwrap().to_owned();
    let out = scryer(&["--replay", &fixture, "--at", "500", "--out-dir", &dir]);
    assert!(!out.status.success(), "500 s is past a 20 s flight");
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("past the end"),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn every_requested_instant_becomes_its_own_frame() {
    if !can_render() {
        return;
    }
    let out_dir = scratch("instants");
    let fixture = fixture().to_str().unwrap().to_owned();
    let dir = out_dir.to_str().unwrap().to_owned();
    let assets = assets().to_str().unwrap().to_owned();
    let out = scryer(&[
        "--replay",
        &fixture,
        "--assets",
        &assets,
        "--at",
        "2.5",
        "--at",
        "12.5",
        "--out-dir",
        &dir,
    ]);
    assert!(out.status.success(), "playback failed: {}", String::from_utf8_lossy(&out.stderr));
    let names: Vec<String> = std::fs::read_dir(&out_dir)
        .expect("the output directory was created")
        .filter_map(std::result::Result::ok)
        .filter_map(|entry| entry.file_name().to_str().map(str::to_owned))
        .collect();
    // A request at 2.5 s is answered by the first record at or after it: the
    // recording steps by 0.1 s, so 2.5 s exactly.
    assert!(names.contains(&"cam1-2.500000.png".to_owned()), "{names:?}");
    assert!(names.contains(&"cam1-12.500000.png".to_owned()), "{names:?}");
    assert_eq!(names.len(), 2, "one frame per request: {names:?}");
}
