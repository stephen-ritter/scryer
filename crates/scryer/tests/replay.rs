//! `--replay` end to end through the binary.
//!
//! `--list` needs no GPU; frame tests print SKIP when no device is available.

use std::path::{Path, PathBuf};
use std::process::Command;

use image::ImageReader;

/// The recorded run and its `--assets` directory.
fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("camera_record_20s.bin")
}

fn assets() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets")
}

/// An empty scratch directory under `target/`.
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    if dir.exists() {
        std::fs::remove_dir_all(&dir).expect("the scratch directory is ours to clear");
    }
    dir
}

/// Run the binary with these arguments.
fn scryer(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_scryer"))
        .args(args)
        .output()
        .expect("the binary under test was just built")
}

/// Whether a Vulkan device is available; frame tests print SKIP without one.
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
fn listing_a_recording_reports_its_contents() {
    let out = scryer(&["--replay", fixture().to_str().unwrap(), "--list"]);
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "reading a real recording must succeed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    // The counts are properties of the committed fixture.
    assert!(text.contains("records: 200 kept, 0 refused"), "{text}");
    assert!(text.contains("sim time: 0.100000 .. 20.000000 s"), "{text}");
    assert!(text.contains("cameras: 1"), "{text}");
    assert!(text.contains("camera parents: chief"), "{text}");
    assert!(text.contains("camera resolution: 512x512"), "{text}");
    assert!(text.contains("spacecraft: chief"), "{text}");
    assert!(text.contains("bodies: earth"), "{text}");
    assert!(text.contains("epoch: 2019-01-01"), "{text}");
}

#[test]
fn a_report_that_samples_the_faults_says_how_many_it_held_back() {
    // A length prefix with no message behind it: the report lists the first few
    // faults and the total.
    let mut bytes = vec![0u8; 7];
    bytes.extend(std::fs::read(fixture()).expect("the committed recording is part of the test"));
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("sampled-faults.bin");
    std::fs::write(&path, bytes).expect("writing the damaged copy");

    let out = scryer(&["--replay", path.to_str().unwrap(), "--list"]);
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "damage at the head must not lose the recording: {text}");
    assert!(
        text.contains("records: 200 kept, 7 refused"),
        "the seven holes are counted and none of the recording's own records go with them: {text}"
    );
    let named = text.lines().filter(|line| line.starts_with("refused: ")).count();
    assert_eq!(named, 6, "five faults named, then the count of what was not: {text}");
    assert!(text.contains("2 more, counted in the record line and not listed"), "{text}");
}

/// Drop the first record's message but keep its length prefix.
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
    // The epoch is only in the first messages, so the report must flag its absence.
    let damaged = head_damaged(
        &std::fs::read(fixture()).expect("the committed recording is part of the test"),
    );
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("lost-head.bin");
    std::fs::write(&path, damaged).expect("writing the damaged copy");

    let out = scryer(&["--replay", path.to_str().unwrap(), "--list"]);
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "one lost record must not lose the recording: {text}");
    assert!(text.contains("records: 199 kept, 1 refused"), "{text}");
    assert!(
        text.contains("sim time: 0.200000 .. 20.000000 s"),
        "the rest of the recording is still there: {text}"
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
    // Two epochs half a year apart light Earth from opposite sides.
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

/// Render one instant under `epoch` into its own directory and return the frame.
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

/// Mean luma of a frame.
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
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("not-a-recording.bin");
    std::fs::write(&path, vec![0xa5u8; 4096]).expect("writing the control file");
    let out = scryer(&["--replay", path.to_str().unwrap(), "--list"]);
    assert!(
        !out.status.success(),
        "junk must not read as a recording: {}",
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
    // A truncated final record: earlier records play and the damage is reported.
    let bytes = std::fs::read(fixture()).expect("the committed recording is part of the test");
    let cut = bytes.len() / 2;
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("truncated.bin");
    std::fs::write(&path, &bytes[..cut]).expect("writing the truncated copy");
    let out = scryer(&["--replay", path.to_str().unwrap(), "--list"]);
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "the readable half of a recording is still readable: {text}");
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
fn playing_a_recording_writes_its_camera_frames() {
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
fn a_camera_the_recording_never_configured_is_refused() {
    let fixture = fixture().to_str().unwrap().to_owned();
    let dir = scratch("absent-camera").to_str().unwrap().to_owned();
    let out = scryer(&["--replay", &fixture, "--camera", "7", "--out-dir", &dir]);
    assert!(!out.status.success(), "camera 7 was never in the recording");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("camera 7 is not in this recording"), "{err}");
    assert!(err.contains("configures 1"), "the refusal should name what is there: {err}");
}

#[test]
fn a_time_past_the_end_of_the_recording_is_refused() {
    let fixture = fixture().to_str().unwrap().to_owned();
    let dir = scratch("past-the-end").to_str().unwrap().to_owned();
    let out = scryer(&["--replay", &fixture, "--at", "500", "--out-dir", &dir]);
    assert!(!out.status.success(), "500 s is past a 20 s recording");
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
    // The recording steps by 0.1 s, so 2.5 s is answered exactly.
    assert!(names.contains(&"cam1-2.500000.png".to_owned()), "{names:?}");
    assert!(names.contains(&"cam1-12.500000.png".to_owned()), "{names:?}");
    assert_eq!(names.len(), 2, "one frame per request: {names:?}");
}
