//! A window that opens, draws, and keeps drawing.
//!
//! This runs the real binary, because everything the window touches — the
//! display server, the swapchain, the interface layer — only exists once the
//! process is up. A display server is not a given: the same suite runs on a build
//! machine with none, and there the test says so and passes. Where one is
//! available the test asks for what a person watching would notice — a window
//! that reports itself open and then advances through the recording rather than
//! stopping on the first frame it managed to draw.

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// A recorded world: enough records that a stalled window is distinguishable from
/// a slow one.
fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/camera_record_20s.bin")
}

/// The `--assets` directory the vendored scene files live in. Cargo runs a test
/// from its own package directory, so the default would look in the wrong place.
fn assets() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets")
}

/// Whether there is anywhere a window could be shown.
fn display_available() -> bool {
    ["DISPLAY", "WAYLAND_DISPLAY"]
        .iter()
        .any(|name| std::env::var_os(name).is_some_and(|value| !value.is_empty()))
}

/// The line as it would read on a terminal.
///
/// The log writer colours field names and values, and the escapes land between a
/// field and its number; reading a number out of a log line means dropping them.
fn plain(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut chars = line.chars();
    while let Some(c) = chars.next() {
        if c != '\u{1b}' {
            out.push(c);
            continue;
        }
        if chars.next() == Some('[') {
            // A CSI sequence runs to its final letter.
            for c in chars.by_ref() {
                if c.is_ascii_alphabetic() {
                    break;
                }
            }
        }
    }
    out
}

/// The record number out of a line like `... record=37 ...`, if it is one.
fn record_in(line: &str) -> Option<u32> {
    let tail = plain(line).split("record=").nth(1)?.to_owned();
    let digits: String = tail.chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

/// The window's log, one line at a time, whenever it says something.
///
/// The read happens on its own thread because a window that is open and idle says
/// nothing at all, and a blocked read cannot be given a deadline.
fn log_lines(log: std::process::ChildStdout) -> mpsc::Receiver<String> {
    let (lines, coming) = mpsc::channel();
    std::thread::spawn(move || {
        for line in BufReader::new(log).lines() {
            let Ok(line) = line else { break };
            if lines.send(line).is_err() {
                break;
            }
        }
    });
    coming
}

#[test]
fn a_window_shows_a_recording_and_keeps_showing_it() {
    if !display_available() {
        eprintln!(
            "skipped: neither DISPLAY nor WAYLAND_DISPLAY is set, so there is nowhere to open \
             a window. Run the suite inside a desktop session, or under `xvfb-run`, to exercise \
             this."
        );
        return;
    }
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("window");
    let mut child = Command::new(env!("CARGO_BIN_EXE_scryer"))
        .env("RUST_LOG", "scryer::gui=debug")
        .args([
            "--gui",
            "--assets",
            assets().to_str().unwrap(),
            "--replay",
            fixture().to_str().unwrap(),
            "--out-dir",
            dir.to_str().unwrap(),
        ])
        // The log goes where the renderer writes it: its standard output.
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the binary under test was just built");
    let log = log_lines(child.stdout.take().expect("the window's log was piped"));

    // Reading until the window has shown five different records, or twenty seconds
    // have gone by. What it said is kept either way: a view that fails is worth
    // reading about.
    let mut said = Vec::new();
    let mut seen: Vec<u32> = Vec::new();
    let mut opened = false;
    let deadline = Instant::now() + Duration::from_secs(20);
    while Instant::now() < deadline && seen.len() < 5 {
        let Ok(line) = log.recv_timeout(deadline.saturating_duration_since(Instant::now())) else {
            break;
        };
        said.push(line);
        let line = said.last().expect("the line was just kept");
        opened |= line.contains("showing a window");
        if let Some(record) = record_in(line) {
            if !seen.contains(&record) {
                seen.push(record);
            }
        }
    }
    let _ = child.kill();
    let _ = child.wait();

    assert!(opened, "the window never reported itself open. It said:\n{}", said.join("\n"));
    assert!(
        seen.len() >= 5,
        "the window drew {} distinct records in twenty seconds, so it is not playing. It \
         said:\n{}",
        seen.len(),
        said.join("\n")
    );
}
