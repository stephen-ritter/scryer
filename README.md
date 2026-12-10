# scryer

scryer is a headless scene generator for [Basilisk](https://github.com/BASIS-Share/Basilisk)
simulations. It speaks the live `vizProtobufferMessage` protocol that Basilisk's
`vizInterface` module uses to drive a scene renderer, renders the scene with
Vulkan, and answers image requests with camera views.

Where the two-way op-nav protocol is used, scryer is a drop-in replacement for
Basilisk's shipped renderer: Basilisk connects to `tcp://127.0.0.1:5556`, scryer
answers, and the simulation stays in lockstep.

## Building

Requires a stable Rust toolchain (edition 2021) and a Vulkan loader with a
working ICD (`vulkaninfo --summary` should list at least one device).

```bash
cargo build --release
./scripts/check.sh   # fmt, lints, tests, dependency and asset gates
```

### Generated code

Generated sources are committed and never rebuilt implicitly; `check.sh` fails
if any of them has drifted from its input.

| what | file | regenerate with | tooling |
| ---- | ---- | --------------- | ------- |
| protobuf types | `crates/viz-wire/src/gen/viz_protobuffer_message.rs` | `scripts/gen_proto.sh` | `protoc` + `cargo install --locked protoc-gen-prost` |
| Rust license inventory | `LICENSES/RUST-THIRD-PARTY.txt` | `scripts/gen_licenses.sh` | `cargo install --locked --features cli cargo-about` |

Regenerate deliberately, review the diff, and commit input and output together.

## Running

```bash
scryer                        # bind tcp://127.0.0.1:5556 and serve
scryer --bind tcp://0.0.0.0:5556 --assets assets/
scryer --dump-images frames   # save every rendered PNG
scryer --no-glow              # draw planets without the limb glow
```

None of these needs an X11 or Wayland session; the renderer draws offscreen.
`--gui` is the only flag that asks for a display. `--dump-images` creates the
directory before the first tick, and a path that cannot hold a directory stops
the run with that path in the message.

## Playing back a recorded flight

`vizInterface` can write its scene stream to a file instead of a socket. scryer
reads those files back:

```bash
scryer --replay flight.bin --list                        # contents, no GPU needed
scryer --replay flight.bin --camera 1 --at 12.5 --out-dir frames
scryer --replay flight.bin --every 50 --out-dir frames
scryer --replay flight.bin --epoch 2019-01-01 --at 12.5   # a file missing its opening
```

A recording carries the same `VizMessage`s the socket carries, so playback feeds
them to the same handler a live world does: same decode, same scene assembly,
same renderer. Frames are written as `cam<id>-<sim seconds>.png`, the name
Basilisk's camera module uses, with the camera id first so that two cameras
cannot collide. A time past the end of the file, or a camera the file never
configured, is an error rather than a substitution.

`--list` needs no graphics device. A 20-second recording is committed at
`crates/scryer/tests/fixtures/camera_record_20s.bin`, with a sidecar naming the
scenario, the Basilisk version, and the command that regenerates it.

Worth knowing about the format: a headless world that renders camera images
writes a record's length prefix and drops its body, because the render path
returns between the two writes. A reader that trusts lengths therefore slides
into the next message and loses everything after the first gap.
`crates/viz-wire/src/recording.rs` validates each message instead — sequence and
sim time must both advance — and steps over what fails. On a 47 MB camera
recording this reads 34,093 messages and refuses 707; the refusals account
exactly for the 1,414 two-byte prefixes that separate the file from a repaired
copy. `--list` reports how many records it stepped over.

A run's epoch is carried only in the first message, so a file missing its
opening has no sun direction. `--list` says so rather than reporting a clean
file:

```text
epoch: 2019-01-01
epoch: none (the sun has no direction: pass --epoch)
```

`--epoch 2019-01-01` supplies it through the same path a live world's first
message takes. On a 30-second flight with one camera at 0.5 Hz, one instant
drawn three ways:

| source | mean luma | brightest | pixels above sky | mean difference from the live frame |
| --- | --- | --- | --- | --- |
| live renderer, world still holding its epoch | 2.85 | 69 | 8606 | — |
| playback with `--epoch 2019-01-01` | 2.95 | 71 | 8682 | 0.163 |
| playback left to the fallback direction | 8.89 | 130 | 9234 | 6.088 |

The named epoch lands 0.163 luma from the frame the world drew; the fallback
lands 6.088 away with the same silhouette in the same place, so the difference
is light, not geometry. `crates/scryer/tests/replay.rs` holds that check on the
committed fixture.

## Windowed mode

`--gui` opens a window instead of serving unseen:

```bash
scryer --gui                              # a live world, drawn as messages arrive
scryer --gui --replay flight.bin          # a recording, with transport controls
```

The window is the headless renderer with a display attached, not a second
renderer. `crates/gui-vk` takes the device `renderer-vk` already opened, blits
the finished frame into the swapchain image it acquired, and draws the interface
over it in one pass. The scene comes from the same call that answers the wire, so
what a world receives and what a person sees are the same pixels. When a world
asks for an image while the window is open there are two renders — one at the
requested size, one at the window's — because scaling one into the other would
put a filter between a camera and its picture.

The panel shows what feeds the window (socket or recording), the sim clock, and
the tick count, and holds the choices worth making while looking at a view: one
line per camera the world registered, the limb-glow switch, save frame, quit.
Over a recording it adds a record slider and play/pause; playback steps no faster
than one record per 200 ms and reports unreadable records, so a recording with
gaps in it does not read as a complete one. A window with nothing to draw says
`no frame yet` rather than showing black. Closing the window or pressing Escape
exits.

A world sends a scene message every step, and every one makes the view stale. The
window repaints at about 15 Hz — the newest state, not every intermediate one —
while image requests are answered as they arrive at the requested size. A render
pass longer than 500 ms is logged, since from outside the process the only sign
is a desktop reporting an unresponsive window. A socket that cannot be bound is
reported on the panel with its reason, rather than the panel describing a socket
the process no longer holds.

Windowed mode needs a display server and a device that can present to it:
`VK_KHR_swapchain` plus the platform surface extension, both checked before the
device is opened and refused by name when absent. A window is up about 0.8 s
after the process starts (NVIDIA driver, debug build, recording loaded), and
playback holds five records a second on that driver and on software Vulkan.
Both modes run clean under the Khronos validation layer on the NVIDIA driver and
on `lavapipe`.

`crates/scryer/tests/window.rs` runs the real binary when the suite has a
display: the window reports itself open and then shows five different records
within twenty seconds. Without `DISPLAY` or `WAYLAND_DISPLAY` it reports that and
passes; to exercise it headlessly, `xvfb-run -a cargo test -p scryer --test
window`.

## Wire protocol (summary)

scryer binds a ZeroMQ REP socket and answers Basilisk's REQ requests:

| request                                | reply                        |
| -------------------------------------- | ---------------------------- |
| `PING`                                 | `PONG`                       |
| `SIM_UPDATE`, ``, ``, `<VizMessage>`   | `OK`                         |
| `REQUEST_IMAGE_<cameraID>`             | `<u32 len>`, `<PNG bytes>`   |
| `REQUEST_INPUT`                        | `VIZARD_INPUT`, `<VizInput>` |

`crates/viz-wire/src/frames.rs` is the codec for every row above, checked frame
by frame against the Basilisk `vizInterface` module.

## What it draws

Planets draw as lit spheres with equirectangular albedo (plus optional normal
maps) under the scene's sun direction, over the background the camera asked for.
An unset `sky_box`, or one that says `black`, draws no sky; naming a skybox
brings in the equirectangular panorama. This matters beyond appearance: a star
field laid behind a planet is light exactly where an op-nav estimator fits a
limb, and the same planet reads 0.13 deg off truth against a dark background and
5.32 deg with the panorama in frame.

A planet's map is laid on geographically: the texture's top row is the body's
`+Z`, its `u = 0.5` meridian faces `+X`, and longitude runs east from there —
the planet-fixed frame Basilisk and SPICE use. The sky panorama keeps its own
convention (pole on `+Y`) because it is sampled by direction and never meets the
mesh.

Spacecraft draw as their real geometry at true physical size: a mesh from
`CustomModel.modelPath` (a Wavefront `.obj` or a named primitive — `CUBE`,
`CYLINDER`, `CAPSULE`, `SPHERE`, `HI_DEF_SPHERE`), a `modelDictionaryKey`, or a
procedural stand-in for the built-in models. A camera inside its own craft's hull
skips that craft's mesh.

An operator may drop `.obj` files into the `--assets` directory, keyed by
lower-cased stem (`bsksat.obj`, `6usat.obj`, a custom model's name); an overlay
always wins over the stand-in. The default stand-in is a 5.0 m by 5.7 m array on
a small bus, with a single-sided panel: broadside it spans 86 x 98 px where the
reference measures 85 x 98, its lit band holds for about 150 deg of attitude and
disappears two degrees further, and an empty model key selects the same model.

An `.obj` is mirrored in `y` on import so a model file draws the same way as in
Basilisk's visualization tooling. Primitives and procedural stand-ins do not pass
through an importer and are not mirrored.

Craft and planets take their light differently, because they use two lighting
models. A planet's map is multiplied directly —
`albedo * (0.05 + max(dot(n, sun), 0))` — while a model is lit in linear light
and re-encoded for display, with an ambient floor of 0.097 and a sun of 1.35.
Without that second model a white surface broadside to the sun reads 13/255
instead of 88, and a bus edge-on to the sun reads charcoal. Both curves are in
`crates/renderer-vk/src/material.rs`.

Dictionary models take a brighter paint than an unpainted custom model: scryer
draws built-ins at 188, placed at the middle of the reference's measured spread
(mean 207, max 255), because a flat plate has one angle where a lattice has
several. An unpainted custom model keeps the default gray of 136, which reaches
the frame as 159 through the pipeline.

A craft's paint is resolved in order, and the first answer that reaches the
frame wins: the image the wire names (`customTexturePath`), then the image the
mesh's `.mtl` names (`map_Kd`), then a colour — the wire's, else the material's
`Kd`, else the default gray. Two parts of that ladder are deliberate. `Ka`, `Ks`,
`Ns`, `Ni` and `illum` are read past: every mesh is lit by one lighting model, and
a file arriving with its own ambient and specular terms would move a craft away
from it with nothing checking the result. And a mesh with no `vt` lines is never
painted with an image — every corner reads `uv (0, 0)`, so an image across it
would be one texel — while its colour is still applied.

Reading a material file means reading a file: nothing is downloaded. A `.mtl` is
opened beside the mesh the world named, and a texture beside that. Third-party
model and texture bundles are never read, fetched, or committed; they are licensed
for research use only, and `scripts/check_provenance.sh` fails the build if a file
arrives that looks like one.

Planets add a grazing glow that a bare Lambert surface does not:
`strength_body * 2.92 * exp(-dot(n, view) / 0.36)`, gated on daylight and added
in display space with a pale-blue tint. Its shape follows three facts: it belongs
to bodies with air (the Moon shows none; Earth and Mars read 44 and 29 levels at
the horizon, in the ratio of the `strength` values their body dictionary carries),
it is a function of the view rather than the sun, and it is composited *inside*
the silhouette rather than around it. `scryer --no-glow` draws the same world
without it.

The world can switch it off, and that outranks any local default:
`atmospheresOff` in the first message's settings, where only `1` means off — `0`
and `-1` both leave the atmosphere on. `tests/acceptance/accept_orrery.sh` and
`crates/scryer/tests/frame_checks.rs` treat the world's flag and `--no-glow` as
equivalent, and both as different from the default.

Everything renders rebased at the camera: `f32` coordinates carry about 2 m of
resolution at 25,000 km, enough to place a planet and not enough to hold a 3 m
mesh together, so model positions reach the shader as `f64` offsets from the
camera.

## What the frame checks hold

`crates/scryer/tests/frame_checks.rs` renders worlds it writes itself — one
scene message each, framed as a scene file and played back through the binary —
and measures the pixels against facts with another source: a body's radius at a
range, the sun's direction, a mesh's size, an attitude's sense, whether a world
has air. No image is compared to another renderer's, no golden picture is
committed, and no test boots a simulation.

| check | scene | measured |
| --- | --- | --- |
| a planet is its own size | Earth at 60 000 km, Moon at 20 000 km | 106.0 px and 86.5 px radius, against 107.2 and 87.4 from the body table |
| a mesh is its own size | 30 m × 6 m cuboid at 1 km | 30 × 6 columns, against 30.1 × 6.0 |
| air scatters past the surface | Earth, glow on against `--no-glow` | limb band lifts 19.25 luma where `Material::haze` predicts 19.23, mid-disc 6.67 against 6.64 |
| rock does not | the same pair on the Moon | 0 of 22 000 pixels differ at all |
| the sun's phase drives the light | Moon at phases 0, 60, 90, 120 deg | 63.8, 33.6, 14.9 predicted from the full frame alone: ratios 0.946, 0.920, 0.933 |
| the sun's side decides which half | half-lit Moon, sun on each flank | day 53.4 against night 7.6, and the halves change places |
| a turned craft is drawn turned | cube hung 10 m along body `+x`, yawed ±90 deg | payload at dx +9.5, then dy +9.5 and −10.5 |
| no sky is black | `skybox` empty against named | peaks at 0 against 210 |
| a craft wears its material's colour | 40 m cube, `Kd 0.9 0.1 0.1`, against the same mesh with no `.mtl` | 255, 33, 33 against 161, 161, 161 over 1600 px |
| `map_Kd` paints over `Kd` | same cube, image line added against removed | 26, 37, 255 against 255, 33, 33 |
| the wire's texture reaches the frame | `customTexturePath`, no material file | 26, 255, 37 against 161, 161, 161 |
| two craft on one mesh keep their paint | same obj named red then blue, 60 m apart | 255, 26, 26 over 1640 px against 26, 26, 255 over 1640 |

Every check has a control that can break it, and the controls have been broken on
purpose: doubling the haze width in the CPU twin and leaving the shader alone
moves the prediction to 26.8 against a measured 19.3 and fails; negating the sun
direction in scene assembly fails six of the nine lighting-related checks,
including ones that do not look like lighting tests, because a back-lit Moon drops
below the sky threshold and stops being a disc at all.

## Layout

| path                | what                                          |
| ------------------- | --------------------------------------------- |
| `crates/viz-wire`   | protobuf types, wire codec, recorded scene files |
| `crates/scene-core` | renderer-agnostic scene model and math        |
| `crates/scene-assets` | mesh/texture loading and asset manifests    |
| `crates/renderer-vk` | Vulkan (ash) headless renderer               |
| `crates/gui-vk`     | the window: swapchain and egui over the frames  |
| `crates/scene-io`   | obj meshes and primitives, obj read and write |
| `crates/scryer`     | the binary: wire server and recording playback |
| `assets/`           | scene assets (see `assets/MANIFEST`)          |
| `tests/acceptance`  | an orrery scenario run, graded by orrery       |
| `tests/live_basilisk` | the wire against a live Basilisk world        |
| `LICENSES/`         | third-party license inventory                 |

## Where the numbers come from

The constants above — the 5.0 m by 5.7 m stand-in, the 0.097 ambient floor,
`exp(-mu / 0.36)`, the 188 built-in paint, the pole on `+Z` — were measured in
2026 by running one deterministic Basilisk world through scryer and through
Basilisk's shipped renderer and reading the two sets of frames. They were not
taken from the other program's source, and none of its assets were used: its
meshes, textures and bundles are licensed for research use, are never fetched or
opened here, and `scripts/check_provenance.sh` fails the build if a file that
looks like one appears. The comparison tooling itself is not part of this
repository; the measurements are, along with the checks that hold them.

Two rules governed that work and govern the tests that remain:

* **A comparison is a report, never a verdict.** Agreement between two programs
  can be accidental, so no check here is "matches the other renderer". Each check
  is held against a fact with an independent source: geometry, a declared field,
  a switch in the message.
* **A metric that cannot fail is not evidence.** Every gate has been shown
  failing on purpose — removing the glow moves the limb annuli from 0.0 to
  19.7-23.1 levels, a mesh mapped onto the wrong body axis drops texture phase
  from 0.948 to 0.599, and the acceptance ledger keeps a control run whose frame
  count is expected to be zero.

One open question is stated where it matters: the loader's single `y` mirror on
`.obj` import was measured against a static model in two views (IoU 0.998 against
the alternative's 0.947 ceiling), which cannot distinguish a permutation of axes
of equal extent. The `y` flip is what was measured; it is not claimed to be
another program's import convention.

## Running inside orrery

`tests/acceptance/accept_orrery.sh` runs a scenario `orrery` defines, with orrery
grading the result:

```bash
./tests/acceptance/accept_orrery.sh sim/scenarios/camera_ops.toml
python3 tests/acceptance/read_ledger.py
```

No configuration is needed: scryer is the generator `orrery` runs. Its
`scripts/renderer.sh` starts the binary on the host (`SCRYER_BIN` points at
another build if one lives elsewhere), reads readiness from the kernel's socket
table, records the binary's hash, commit and version where the world can read
them, and stops it on `fleet.sh down`. scryer renders offscreen, and orrery's
services use host networking, so the world's connection reaches it.

Each run appends one row to `target/acceptance/ledger.jsonl` — exit codes, the
generator's hash, frames received, the world's trajectory digest and rate prefix,
the grading result — and `read_ledger.py` prints the rows and the readings that
must agree across runs of the same build.

On `camera_ops.toml`: orrery starts, the world completes, orrery's truth check
passes, 55 frames arrive, and `fleet.sh down` leaves no listener on tcp/5556 and
no pid behind it.

**A renderer must not move the world.** orrery's bench diagnostic — a `.rate-dump`
file at its root, whose first line names who created it, so a flag armed by hand
is left alone — makes the world print the raw `(sim time, |omega|)` series its
trajectory digest hashes. The ledger hashes a fixed 60-tick prefix of that series
and `read_ledger.py` compares it across runs of the same build: two runs of
`camera_snap.toml` agree at `2621548c38af1226`, while nudging one rate by 1e-9
reads `de6f5a1fbc9c6e8a`. The whole-run digest is recorded but never graded on its
own, because runs that stop at different ticks print different digests for that
reason alone.

**Frames must actually arrive.** Point `SCRYER_BIN` at a program that opens
tcp/5556 and answers nothing: orrery still starts, because readiness is a socket
check, and the run records `frames_dumped: 0` while the truth check waits for
telemetry that never arrives and is stopped at rc 124.

```bash
SCRYER_BIN=/path/to/a/silent/listener LABEL=no-answer \
    ./tests/acceptance/accept_orrery.sh sim/scenarios/camera_ops.toml
```

**Sight is graded by the same checks.** Every shipped `[[camera]]` scenario
declares `sky_box = "black"`, so the checks answer NOT APPLICABLE on that
declaration before sampling a pixel. In a copy of the scenario with that value
changed to `sky_box = ""`, the checks report the planet direction derived from
pixels against truth. Reading that number is how the panorama came to be opt-in:
with stars in the frame the same planet read 5.32 deg off truth (and `--no-glow`
5.39, so the glow was not the cause), and with no sky in the frame it reads
**0.13 deg**.

## License

scryer is MIT (see `LICENSE`).

Scene textures and the sky panorama are CC BY 4.0 from Solar System Scope. The
`vizInterface` schema and the celestial body constants come from Basilisk, ISC
from the Autonomous Vehicle Systems Lab at the University of Colorado Boulder;
see `crates/viz-wire/proto/NOTICE.md` and `LICENSES/DERIVATIONS.md`. Per-file
provenance is in `assets/MANIFEST`, and `LICENSES/ATTRIBUTION.txt` is the credit
text a distribution must carry.
