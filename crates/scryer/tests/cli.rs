//! Promises the command line makes before a single pixel is drawn.
//!
//! These run the real binary. Neither needs a graphics device or a Basilisk
//! world: what is under test is what `scryer` does with the paths and ports it is
//! handed, before the renderer has anything to render.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

/// The `--assets` directory the vendored scene files live in.
fn assets() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets")
}

/// A scratch directory under `target/`, emptied first so a leftover from an
/// earlier run cannot answer for the one under test.
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    if dir.exists() {
        std::fs::remove_dir_all(&dir).expect("the scratch directory is ours to clear");
    }
    dir
}

/// Run the renderer to completion with these arguments.
fn scryer(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_scryer"))
        .args(args)
        .output()
        .expect("the binary under test was just built")
}

#[test]
fn an_image_dump_directory_is_made_before_anything_renders() {
    // Two directories deep and absent: the shape that used to fail. Nothing ever
    // connects to this socket, so if the directory appears it can only be because
    // starting up made it - not because a render wrote a file into it.
    let dir = scratch("dump-images").join("runs").join("frames");
    let mut child = Command::new(env!("CARGO_BIN_EXE_scryer"))
        .args([
            "--assets",
            assets().to_str().unwrap(),
            "--dump-images",
            dir.to_str().unwrap(),
            "--bind",
            "tcp://127.0.0.1:5599",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("the binary under test was just built");

    let made = (0..100).any(|_| {
        dir.is_dir() || {
            std::thread::sleep(Duration::from_millis(100));
            false
        }
    });
    let _ = child.kill();
    let _ = child.wait();

    assert!(made, "--dump-images {} never created the directory", dir.display());
}

#[test]
fn a_dump_path_that_cannot_hold_a_directory_says_so_and_stops() {
    // A regular file where the directory would go. The run cannot dump anything,
    // so it has to fail now with the path in the message - not serve a whole
    // flight and warn once per image.
    let home = scratch("dump-blocked");
    std::fs::create_dir_all(&home).expect("the scratch directory is ours to make");
    let blocker = home.join("not-a-directory");
    std::fs::write(&blocker, b"").expect("the scratch file is ours to make");
    let wanted = blocker.join("frames");

    let out = scryer(&["--dump-images", wanted.to_str().unwrap()]);
    let noise = String::from_utf8_lossy(&out.stderr);

    assert!(!out.status.success(), "a dump path that cannot exist must not start a run");
    assert!(
        noise.contains("image dump directory") && noise.contains(&wanted.display().to_string()),
        "the failure must name the path it could not make: {noise}"
    );
}
