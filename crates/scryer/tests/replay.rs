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
    // The date Basilisk's own module defaults its epoch to. Said in the report so
    // that a file which does carry one is distinguishable from one that lost it.
    assert!(text.contains("epoch: 2019-01-01"), "{text}");
}

#[test]
fn a_report_that_samples_the_faults_says_how_many_it_held_back() {
    // The shape Basilisk 2.12.2 leaves whenever a camera runs headless: a length
    // prefix with no message behind it, once per rendered frame - hundreds in a
    // minute-long flight (the yard's 47 MB recording held 707). The report names
    // the first few and counts the rest, because five lines with no total reads as
    // "five things wrong" about a file that is wrong seven hundred times.
    let mut bytes = vec![0u8; 7];
    bytes.extend(std::fs::read(fixture()).expect("the committed recording is part of the test"));
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("sampled-faults.bin");
    std::fs::write(&path, bytes).expect("writing the damaged copy");

    let out = scryer(&["--replay", path.to_str().unwrap(), "--list"]);
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "damage at the head must not lose the flight: {text}");
    assert!(
        text.contains("records: 200 kept, 7 refused"),
        "the seven holes are counted and none of the flight's own records go with them: {text}"
    );
    let named = text.lines().filter(|line| line.starts_with("refused: ")).count();
    assert_eq!(named, 6, "five faults named, then the count of what was not: {text}");
    assert!(text.contains("2 more, counted in the record line and not listed"), "{text}");
}

/// Reproduce Basilisk 2.12.2's hole exactly, in the file's own shape: the first
/// record's length, then nothing, then the record after it. Not a truncation - the
/// writer emitted the length and returned before writing the message, so the file
/// keeps describing itself and only that one record is missing.
fn head_damaged(bytes: &[u8]) -> Vec<u8> {
    let mut at = 0usize;
    let mut length = 0u64;
    loop {
        let byte = bytes[at];
        at += 1;
        length |= u64::from(byte & 0x7f) << (7 * (at - 1));
        if byte & 0x80 == 0 {
            break;
        }
    }
    let dropped = usize::try_from(length).expect("the fixture's first record fits");
    let mut out = bytes[..at].to_vec();
    out.extend_from_slice(&bytes[at + dropped..]);
    out
}

#[test]
fn a_recording_that_lost_its_opening_says_its_epoch_is_gone() {
    // The epoch is the reason this matters more than one lost record. Basilisk
    // attaches it only while it is fresh - the first message of the run - so the
    // head hole takes away every renderer's ability to place the sun. The report
    // has to say so, or the frames come out dark and nobody knows why.
    let damaged = head_damaged(
        &std::fs::read(fixture()).expect("the committed recording is part of the test"),
    );
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("lost-head.bin");
    std::fs::write(&path, damaged).expect("writing the damaged copy");

    let out = scryer(&["--replay", path.to_str().unwrap(), "--list"]);
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "one lost record must not lose the flight: {text}");
    assert!(text.contains("records: 199 kept, 1 refused"), "{text}");
    assert!(
        text.contains("sim time: 0.200000 .. 20.000000 s"),
        "the rest of the flight is still there: {text}"
    );
    assert!(
        text.contains("epoch: none (the sun has no direction: pass --epoch)"),
        "a file with no epoch must not report a clean bill of health: {text}"
    );
}

#[test]
fn an_epoch_named_on_the_command_line_moves_the_sun() {
    if !can_render() {
        return;
    }
    // Same recording, same instant, two start times half a year apart: the sun
    // reaches Earth from opposite sides, so the light the planet holds has to
    // change. Ignore the flag in the code and the two frames are identical and
    // this fails - which is the only way to know `--epoch` reaches the renderer at
    // all rather than just satisfying the parser.
    let damaged = head_damaged(
        &std::fs::read(fixture()).expect("the committed recording is part of the test"),
    );
    let source = Path::new(env!("CARGO_TARGET_TMPDIR")).join("sun-move.bin");
    std::fs::write(&source, damaged).expect("writing the damaged copy");
    let january = render_at(&source, "2019-01-01T00:00:00", "epoch-january");
    let july = render_at(&source, "2019-07-01T00:00:00", "epoch-july");

    let (jan, jul) = (mean_luma(&january), mean_luma(&july));
    for (name, path, value) in [("January", &january, jan), ("July", &july, jul)] {
        assert!(value > 1.0, "{name} at {path:?}: mean luma {value}, so nothing was lit");
    }
    let change = ((jan - jul) / jan.max(f64::EPSILON)).abs();
    assert!(
        change > 0.08,
        "half a year of orbit moved the mean luma only {change:.3}: {jan:.2} vs {jul:.2}, so \
         the named epoch is not deciding the lighting"
    );
}

/// Draw one instant of a recording under a named start time, into its own
/// directory, and give back the frame.
fn render_at(source: &Path, epoch: &str, dir: &str) -> PathBuf {
    let out_dir = scratch(dir);
    let out = scryer(&[
        "--replay",
        source.to_str().unwrap(),
        "--at",
        "10",
        "--epoch",
        epoch,
        "--assets",
        assets().to_str().unwrap(),
        "--out-dir",
        out_dir.to_str().unwrap(),
    ]);
    assert!(
        out.status.success(),
        "{epoch}: playback failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let frames: Vec<PathBuf> = std::fs::read_dir(&out_dir)
        .expect("the output directory was created")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    assert_eq!(frames.len(), 1, "one requested instant is one frame: {frames:?}");
    frames.into_iter().next().expect("one frame")
}

/// Mean luma of a frame: how much light the whole view holds.
fn mean_luma(path: &Path) -> f64 {
    let image = (|| -> Result<image::DynamicImage, image::ImageError> {
        ImageReader::open(path)?.decode()
    })()
    .unwrap_or_else(|err| panic!("{} is not a readable image: {err}", path.display()));
    let grey = image.to_luma8();
    let pixels = grey.as_raw();
    pixels.iter().map(|&pixel| f64::from(pixel)).sum::<f64>() / pixels.len().max(1) as f64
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
