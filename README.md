# scryer

scryer is a headless scene renderer for [Basilisk](https://github.com/BASIS-Share/Basilisk)
simulations. It implements the `vizProtobufferMessage` protocol that Basilisk's
`vizInterface` module uses to drive a renderer, draws the scene with Vulkan, and
answers image requests with camera views.

For the two-way op-nav protocol, scryer replaces Basilisk's shipped renderer:
Basilisk connects to `tcp://127.0.0.1:5556`, scryer answers, and the simulation
stays in lockstep.

## Building

Requires a stable Rust toolchain (edition 2021) and a Vulkan loader with a
working ICD (`vulkaninfo --summary` should list at least one device).

```bash
cargo build --release
./scripts/check.sh   # fmt, lints, tests, dependency and asset checks
```

### Generated code

Generated sources are committed and never rebuilt implicitly; `check.sh` fails
if any of them differs from its input.

| what | file | regenerate with | tooling |
| ---- | ---- | --------------- | ------- |
| protobuf types | `crates/viz-wire/src/gen/viz_protobuffer_message.rs` | `scripts/gen_proto.sh` | `protoc` + `cargo install --locked protoc-gen-prost` |
| Rust license inventory | `LICENSES/RUST-THIRD-PARTY.txt` | `scripts/gen_licenses.sh` | `cargo install --locked --features cli cargo-about` |

Commit the input and the regenerated output together.

## Running

```bash
scryer                        # bind tcp://127.0.0.1:5556 and serve
scryer --bind tcp://0.0.0.0:5556 --assets assets/
scryer --dump-images frames   # save every rendered PNG
scryer --no-glow              # draw planets without the limb glow
```

Rendering is offscreen; only `--gui` needs a display. `--dump-images` creates
its directory at startup and exits with an error if it cannot. Each image is
named `<n>-t<seconds>-cam<id>.png`: a counter across all cameras, the sim time
of the scene it shows, and the camera.

## Playing back a recording

`vizInterface` can write its scene stream to a file instead of a socket. scryer
reads those files:

```bash
scryer --replay run.bin --list                        # contents, no GPU needed
scryer --replay run.bin --camera 1 --at 12.5 --out-dir frames
scryer --replay run.bin --every 50 --out-dir frames
scryer --replay run.bin --epoch 2019-01-01 --at 12.5   # recording without its first message
```

Playback feeds the recorded `VizMessage`s through the same handler as a live
simulation. Frames are written as `cam<id>-<sim seconds>.png`. A time past the
end of the file, or a camera the file never configured, is an error.

Basilisk's headless camera path sometimes writes a record's length prefix
without its body. `crates/viz-wire/src/recording.rs` validates each message
(sequence number and sim time must both advance) and skips records that fail;
`--list` reports how many it skipped.

The epoch is carried only in the first message. A file that lacks it has no sun
direction, and `--list` says so (`epoch: none (the sun has no direction: pass
--epoch)`). `--epoch` supplies it.

## Windowed mode (alpha)

```bash
scryer --gui                         # a live simulation, drawn as messages arrive
scryer --gui --replay run.bin        # a recording, with playback controls
```

The window uses the same device and render call as headless mode, then blits
the frame into the swapchain and draws an egui panel over it. When the
simulation requests an image while the window is open, scryer renders twice: once
at the requested size and once at the window size.

The panel shows the source (socket or recording), the sim clock and tick count,
one entry per camera, the limb-glow switch, save frame and quit. For recordings
it adds a record slider and play/pause. The window repaints at about 15 Hz;
image requests are answered as they arrive. Escape or closing the window exits.

Windowed mode needs a display server and a device with `VK_KHR_swapchain` and
the platform surface extension. `crates/scryer/tests/window.rs` runs the binary
when `DISPLAY` or `WAYLAND_DISPLAY` is set; to run it headlessly, use
`xvfb-run -a cargo test -p scryer --test window`.

## Protocol

scryer binds a ZeroMQ REP socket and answers Basilisk's REQ requests:

| request                                | reply                        |
| -------------------------------------- | ---------------------------- |
| `PING`                                 | `PONG`                       |
| `SIM_UPDATE`, ``, ``, `<VizMessage>`   | `OK`                         |
| `REQUEST_IMAGE_<cameraID>`             | `<u32 len>`, `<PNG bytes>`   |
| `REQUEST_INPUT`                        | `VIZARD_INPUT`, `<VizInput>` |

`crates/viz-wire/src/frames.rs` implements every row.

## Rendering model

- **Sky.** An unset `sky_box`, or `black`, draws no sky. A named skybox draws
  the equirectangular panorama. Stars behind a planet bias limb-based op-nav, so
  the panorama is opt-in.
- **Planets.** Lit spheres with equirectangular albedo and optional normal maps.
  The texture's top row is the body's `+Z` and `u = 0.5` faces `+X`, the
  planet-fixed frame Basilisk and SPICE use. Shading is
  `albedo * (0.05 + max(dot(n, sun), 0))`.
- **Atmosphere glow.** Bodies with an atmosphere add
  `strength * 2.92 * exp(-dot(n, view) / 0.36)` inside the silhouette, weighted
  by daylight and tinted pale blue. `--no-glow` disables it, as does
  `atmospheresOff = 1` in the first message's settings (`0` and `-1` leave it
  on).
- **Spacecraft.** Drawn at true size from `CustomModel.modelPath` (a Wavefront
  `.obj` or a primitive: `CUBE`, `CYLINDER`, `CAPSULE`, `SPHERE`,
  `HI_DEF_SPHERE`), a `modelDictionaryKey`, or a procedural placeholder (a
  5.0 m × 5.7 m array on a small bus). An `.obj` in `--assets`, named by the
  lower-cased model key (`bsksat.obj`, `6usat.obj`), overrides the placeholder.
  A camera inside its own spacecraft's hull skips that mesh. `.obj` files are
  mirrored in `y` on import; primitives and placeholders are not.
- **Multi-shapes.** Each `MultiShape` of a spacecraft entry is drawn with it:
  the named primitive scaled by `dimensions` (as `CustomModel.scale`), at
  `position` and turned by the MRP `rotation` in the body frame, in
  `positiveColor` for a `currentValue` of zero or more and `negativeColor`
  below. `isOn = -1` hides a shape. Basilisk's MuJoCo scenes send every geom of
  a body after its first this way; a part's shapes draw even when nothing names
  its model.
- **Spacecraft lighting.** Models are lit in linear light with an ambient floor
  of 0.097 and a sun of 1.35, then re-encoded for display
  (`crates/renderer-vk/src/material.rs`). Built-in models use paint level 188;
  unpainted custom models use gray 136.
- **Spacecraft paint.** First match wins: the texture named in the message
  (`customTexturePath`), the `.mtl`'s `map_Kd`, then a colour (the message's,
  the `.mtl`'s `Kd`, or the default gray). `Ka`, `Ks`, `Ns`, `Ni` and `illum`
  are ignored. A mesh without `vt` lines is never textured. `.mtl` and texture
  files are read from beside the mesh; nothing is downloaded.
- **Precision.** Everything renders relative to the camera: positions reach the
  shader as `f64` offsets, because `f32` resolution at 25,000 km is about 2 m.

Third-party model and texture bundles licensed for research use only are never
read or committed; `scripts/check_provenance.sh` fails the build if one appears.

## Frame checks

`crates/scryer/tests/frame_checks.rs` writes single-message scene files, plays
them through the binary, and checks the pixels against independent facts:

| check | scene |
| --- | --- |
| planet radius matches the body table | Earth at 60 000 km, Moon at 20 000 km |
| mesh size matches its geometry | 30 m × 6 m cuboid at 1 km |
| glow appears on bodies with air and matches the CPU model | Earth, glow on vs `--no-glow` |
| no glow on airless bodies | Moon, glow on vs off |
| brightness follows sun phase | Moon at 0, 60, 90, 120 deg |
| the lit half faces the sun | half-lit Moon, sun on each side |
| attitude rotates the model | cube 10 m along body `+x`, yawed ±90 deg |
| no sky is black | empty vs named `skybox` |
| `.mtl` `Kd` colours the mesh | 40 m cube with and without `.mtl` |
| `map_Kd` overrides `Kd` | same cube, image line added vs removed |
| message texture reaches the frame | `customTexturePath`, no `.mtl` |
| two spacecraft sharing a mesh keep their own paint | same `.obj`, red and blue |

No test compares against another renderer's output or a stored golden image.

## Layout

| path                  | contents                                        |
| --------------------- | ----------------------------------------------- |
| `crates/viz-wire`     | protobuf types, request codec, recorded scene files |
| `crates/scene-core`   | renderer-independent scene model and math       |
| `crates/scene-assets` | mesh/texture loading and asset manifests        |
| `crates/renderer-vk`  | Vulkan (ash) headless renderer                  |
| `crates/gui-vk`       | window: swapchain and egui overlay              |
| `crates/scene-io`     | `.obj` read/write and primitive meshes          |
| `crates/scryer`       | the binary: socket server and recording playback |
| `assets/`             | scene assets (see `assets/MANIFEST`)            |
| `tests/acceptance`    | an orrery scenario run end to end               |
| `tests/live_basilisk` | scryer against a live Basilisk simulation       |
| `LICENSES/`           | third-party license inventory                   |

## Running inside orrery

orrery starts scryer as its renderer through `scripts/renderer.sh`
(`SCRYER_BIN` overrides the binary). `tests/acceptance/accept_orrery.sh` runs an
orrery scenario with scryer and orrery's checks:

```bash
./tests/acceptance/accept_orrery.sh sim/scenarios/camera_ops.toml
python3 tests/acceptance/summarize_runs.py
```

Each run appends a row to `target/acceptance/runs.jsonl`: exit codes, the
renderer's hash, frames received, the check result, and a hash of the first 60
ticks of the simulation's `(sim time, |omega|)` series. `summarize_runs.py`
prints the rows and flags runs of the same build whose hashes differ, which
would mean the renderer affected the simulation.

To confirm the frame count can fail, run a control with a binary that accepts
connections and never answers; it should record `frames_dumped: 0`:

```bash
SCRYER_BIN=/path/to/a/silent/listener LABEL=no-answer \
    ./tests/acceptance/accept_orrery.sh sim/scenarios/camera_ops.toml
```

## License

scryer is MIT (see `LICENSE`).

Scene textures and the sky panorama are CC BY 4.0 from Solar System Scope. The
`vizInterface` schema and the celestial body constants come from Basilisk, ISC
from the Autonomous Vehicle Systems Lab at the University of Colorado Boulder;
see `crates/viz-wire/proto/NOTICE.md` and `LICENSES/DERIVATIONS.md`. Per-file
provenance is in `assets/MANIFEST`, and `LICENSES/ATTRIBUTION.txt` is the credit
text a distribution must carry.
