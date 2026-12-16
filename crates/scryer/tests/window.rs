//! The GUI opens and keeps stepping through a recording, run through the real binary.
//!
//! Without a display server the test prints a skip notice and passes.

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// A recording with enough records to tell a stalled window from a slow one.
fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/camera_record_20s.bin")
}

/// The vendored `--assets` directory; tests run from the package directory.
fn assets() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets")
}

/// Whether a display server is available.
fn display_available() -> bool {
    ["DISPLAY", "WAYLAND_DISPLAY"]
        .iter()
        .any(|name| std::env::var_os(name).is_some_and(|value| !value.is_empty()))
}

/// The line with ANSI escape sequences removed.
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

/// The record number from a line containing `record=37`, if present.
fn record_in(line: &str) -> Option<u32> {
    let tail = plain(line).split("record=").nth(1)?.to_owned();
    let digits: String = tail.chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

/// Stream the window's log lines from a background thread.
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
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the binary under test was just built");
    let log = log_lines(child.stdout.take().expect("the window's log was piped"));

    // Read until five distinct records are shown or twenty seconds pass.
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
