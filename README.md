# scryer

scryer is a headless scene generator for [Basilisk](https://github.com/BASIS-Share/Basilisk)
simulations: it speaks the live `vizProtobufferMessage` wire protocol that
Basilisk's `vizInterface` module uses to drive a scene renderer, renders the
scene with Vulkan on the GPU, and answers image requests with camera views —
the same contract Vizard fulfils: no display, no interactive furniture.

It is a drop-in replacement for Vizard wherever the two-way op-nav protocol is
used: Basilisk dials `tcp://127.0.0.1:5556`, scryer answers, the simulation
stays lockstep.

## Building

Requires a stable Rust toolchain (edition 2021) and a Vulkan loader with a
working ICD (`vulkaninfo --summary` should list at least one device).

```bash
cargo build --release
./scripts/check.sh   # fmt + lints + tests + license gates
```

### Generated code

Generated sources are frozen in the tree and never rebuilt implicitly;
`check.sh` fails if any of them has drifted from its input.

| what | frozen at | regenerate with | one-off tooling |
| ---- | --------- | --------------- | --------------- |
| protobuf types | `crates/viz-wire/src/gen/viz_protobuffer_message.rs` | `scripts/gen_proto.sh` | `protoc` + `cargo install --locked protoc-gen-prost` |
| Rust license inventory | `LICENSES/RUST-THIRD-PARTY.txt` | `scripts/gen_licenses.sh` | `cargo install --locked --features cli cargo-about` |

Regenerate deliberately, review the diff, commit both input and output
together.

## Running

```bash
scryer                        # bind tcp://127.0.0.1:5556 and serve
scryer --bind tcp://0.0.0.0:5556 --assets assets/
scryer --dump-images frames   # save every rendered PNG, making the directory
scryer --no-glow              # draw planets without the limb glow (A/B control)
```

Nothing above needs an X11 or Wayland session: the renderer draws offscreen.
`--gui`, under "Watching it: headed mode", is the one flag that asks for a
display. `--dump-images` creates the directory before the first tick: until it did,
a run reported every image as rendered and warned once per image that the path
did not exist, so the flag's only output went missing with a warning per frame as
the trace. A path that cannot hold a directory now stops the run with that path
in the message.

## Playing back a recorded flight

`vizInterface` can write its scene stream to a file instead of a socket, and
scryer reads those files back:

```bash
scryer --replay flight.bin --list                        # what is in it, no GPU needed
scryer --replay flight.bin --camera 1 --at 12.5 --out-dir frames
scryer --replay flight.bin --every 50 --out-dir frames    # a contact sheet's worth
scryer --replay flight.bin --epoch 2019-01-01 --at 12.5   # a file missing its opening
```

A recording carries the same `VizMessage`s the socket carries, so playback feeds
them to the same handler a live world feeds them to — same decode, same scene
assembly, same renderer — and answers an image request at the instants you name.
Frames land as `cam<id>-<sim seconds>.png`, the name Basilisk's own camera module
gives frames, with the camera id in front so two eyes cannot collide. A time past
the end of the file, or a camera the file never configured, is refused rather
than quietly substituted for.

`--list` needs no graphics device, so a recording can be checked anywhere. One is
committed at `crates/scryer/tests/fixtures/camera_record_20s.bin` for that reason:
200 records of a real yard flight, 115 KB, with a sidecar naming the scenario, the
Basilisk version and the command that regenerates it.

What the writer gets wrong is worth knowing about. A headless world that renders
camera images writes a record's length prefix and drops its body — the render
path returns between the two writes — and a reader that trusts lengths slides into
the next message and loses everything after the first hole.
`crates/viz-wire/src/recording.rs` therefore asks the message
itself — sequence and sim time must both advance — and steps over what fails. A
47 MB recording from a camera flight stops a length-trusting reader at its second
record; this one reads 34,093 messages out of it and refuses 707, and 707
two-byte prefixes is exactly the 1,414 bytes that separate that file from the
repaired copy an offline repair pass writes — which is the check that the
refusals are the writer's holes, and nothing else. A fresh 30 s flight recorded
here, one camera at 0.5 Hz and no renderer attached, leaves 69 holes in its 300
records, which is the same defect rather than a new one.

Those lost records are worth more than themselves. Basilisk attaches the run's
epoch only while it is fresh — the first message of the run — so a file missing
its opening has no sun direction, and a renderer has to guess one. `--list` says
which file it is looking at rather than reporting a clean bill of health:

```text
epoch: 2019-01-01
epoch: none (the sun has no direction: pass --epoch)
```

and `--epoch 2019-01-01` supplies what the file lost, through the same apply path
a live world's first message takes. Measured on that 30 s flight, one instant
drawn three ways:

| how the frame was drawn | mean luma | brightest | pixels above sky | mean difference from the live frame |
| --- | --- | --- | --- | --- |
| the live renderer, while the world ran and still had its epoch | 2.85 | 69 | 8606 | — |
| playback told the epoch (`--epoch 2019-01-01`) | 2.95 | 71 | 8682 | 0.163 |
| playback left to the fallback direction | 8.89 | 130 | 9234 | 6.088 |

The named epoch lands 0.163 luma from the frame the world drew; the guess sits
6.088 away, thirty-seven times further, with the same silhouette in the same
place — so what moved is the light and not the geometry.
`crates/scryer/tests/replay.rs` holds the check on the committed fixture, damaged
the same way inside the test: one instant, two epochs half a year apart, and the
light the planet holds has to move.

## Watching it: headed mode

`--gui` opens a window instead of serving unseen:

```bash
scryer --gui                              # a live world, drawn as its messages arrive
scryer --gui --replay flight.bin          # a recording, with transport controls
```

The window is the headless renderer with a display attached, not a second
renderer. `crates/gui-vk` takes the device `renderer-vk` has already opened, blits
the finished frame into the swapchain image it just acquired, and lays the
interface over it in one pass. The scene comes from the same call that answers the
wire, so what the world receives and what a person sees are the same pixels rather
than two renderings of one scene. When a world asks for an image while the window
is open there are two renders — one at the size the world asked for, one at the
window's — because stretching one into the other would put a filter between a
camera and its picture.

The panel says what feeds the window and what it has been fed: the socket it is
listening on or the recording, the sim clock, the tick count. It holds the choices
worth making while looking at a view — one line per camera the world registered, a
switch for the limb glow, save what is on screen, quit. Over a recording it adds a
record slider and play/pause; playback steps no faster than one record per 200 ms
and reports how many unreadable records the reader stepped over, so a flight with
holes in it does not read as a whole one. A window with nothing to draw says `no
frame yet`, because black alone leaves an operator guessing whether the world is
missing or the renderer is. Closing the window, or Escape, exits.

A world sends a scene message every step it takes, and every one of them makes the
window's view stale. The window paints itself about fifteen times a second at most
— the newest state, not every intermediate one — while a world's image requests are
answered as they arrive, at the size the world asked for. Painting each step
instead keeps the loop inside its own renders, and a display server that cannot get
an answer from an application says so: that pacing was found by timing a window
against `camera_snap.toml`, where draws filled 8.3 s of an 18.9 s run. A pass that
takes over 500 ms is logged when it happens, because from outside the process the
only sign is a desktop complaining that the window has stopped.

The window also outlives its wire. A socket that cannot be bound — the port taken
by a world already running, an address that is not one — is reported on the panel,
with the reason, instead of the panel going on to describe a socket the process no
longer holds.

A headed run needs a display server and a device that can present to it:
`VK_KHR_swapchain` and the platform's surface extension, both checked before the
device is opened and refused by name when absent. On this machine a window is up
0.8 s after the process starts (NVIDIA driver, debug build, recording loaded), and
playback holds its five-records-a-second pace on that driver and on software
Vulkan. Headed and headless both run clean under the Khronos validation layer on
the NVIDIA driver and on `lavapipe` — which is where a swapchain that asked a
surface to composite a frame in a way it does not support, and a pipeline that
never declared its viewport state, were found.

`crates/scryer/tests/window.rs` runs the real binary when the suite has a display.
It asks for what a person would notice: the window reports itself open, then shows
five different records within twenty seconds. That is the check for a loop that
drew one frame and went back to sleep — with the wake-up removed it reports one
distinct record in twenty seconds and fails. Without `DISPLAY` or
`WAYLAND_DISPLAY` it says so and passes; to exercise it on a machine with no
desktop, `xvfb-run -a cargo test -p scryer --test window`.

## Wire protocol (summary)

scryer binds a ZeroMQ REP socket and answers Basilisk's REQ dials:

| request                                | reply                        |
| -------------------------------------- | ---------------------------- |
| `PING`                                 | `PONG`                       |
| `SIM_UPDATE`, ``, ``, `<VizMessage>`   | `OK`                         |
| `REQUEST_IMAGE_<cameraID>`             | `<u32 len>`, `<PNG bytes>`   |
| `REQUEST_INPUT`                        | `VIZARD_INPUT`, `<VizInput>` |

`crates/viz-wire/src/frames.rs` is the codec for every row above, verified
frame by frame against the real Basilisk `vizInterface`.

## What it draws

Planets draw as lit spheres with equirectangular albedo (plus optional normal
maps) under the scene's sun direction, over a background the camera asked for.
An unset `sky_box`, or one that says `black`, draws no sky at all; naming a
skybox brings in the equirectangular panorama. That is measured, and it is not
a small aesthetic point: the reference renderer leaves the frame corners at
zero, and a star field laid over them is light exactly where an op-nav
estimator fits a limb — the same planet read 0.13 deg off truth with a dark
background and 5.32 deg with the panorama in the frame.
A planet's map is laid on geographically: the texture's top row is the body's
`+Z`, its `u = 0.5` meridian faces `+X`, and longitude runs east from there —
the planet-fixed frame Basilisk and SPICE use. The sky panorama keeps its own
convention (pole on `+Y`), because it is sampled by direction and never meets
the mesh.
Spacecraft draw as their real geometry at true physical size: a mesh from
`CustomModel.modelPath` (a Wavefront `.obj` or a named primitive — `CUBE`,
`CYLINDER`, `CAPSULE`, `SPHERE`, `HI_DEF_SPHERE`), a `modelDictionaryKey`, or
a procedural stand-in for Vizard's built-in models. A camera inside its own
craft's hull skips that craft's mesh, the way Vizard's backface culling
hides its interior.

An operator may drop `.obj` files into the `--assets` directory, keyed by
lower-cased stem (`bsksat.obj`, `6usat.obj`, a custom model's name); an
overlay always wins over the stand-in.

The default stand-in is measured rather than copied, because Vizard's mesh file
is licensed and is not read here. `tests/parity/tools/default_model_probe.sh`
flies a known pose at both renderers — two vehicles 100 m out and 15 m apart, one
naming no model and one naming `bskSat`, sun nearly behind the camera — and its
sweep mode (`SPIN_AXIS=y`) turns them through a revolution. What the reference
draws is an array about 5.0 m by 5.7 m carried on a small bus: broadside it
measures 85 x 98 px against scryer's 86 x 98, and through the turn its lit band
holds for some 150 deg of attitude and disappears at two more, which is one flat
panel with a normal rather than the pair of wings this repo drew until the probe
said otherwise. And an empty key is that same model: the reference measures the
two vehicles at 98 px each, ratio 1.00.

`tests/parity/tools/craft_envelope_read.py` grades the turn. At the thirteen
attitudes where the reference's array faces the sun, spans agree to 1.01-1.17
across and 1.00-1.03 along the spin axis. At the eleven where its normal faces
away, the reference is left with its bus - 3.7 x 2.5 m against scryer's full
5.0 x 5.8 - because a single-sided surface is not there in silhouette from
behind, while an opaque panel is. The instrument reports that rather than
grading it away; `--strict` grades those attitudes too, and fails, so the PASS
above is known to be capable of failing.

An `.obj` is mirrored in `y` on import, which is how Vizard displays one, so
a model file draws the same way in either program. The convention was
measured, not read out of Vizard's source: see `tests/parity/tools/`.
Primitives and procedural stand-ins do not pass through an importer and are
not mirrored.

Craft and planets take their light differently, because Vizard shades them
with two different materials. A planet's map is multiplied straight —
`albedo * (0.05 + max(dot(n, sun), 0))` — while a model is lit in linear light
and re-encoded for display, the round trip Vizard's model material makes,
with an ambient floor of 0.097 and a sun of 1.35. The gap was not subtle: on a
white surface turned broadside to the sun the raw multiply reads 13/255 where
Vizard reads 88, so a bus edge-on to the sun came out charcoal. Both curves
are in `crates/renderer-vk/src/material.rs`, measured by the probe sphere under
`tests/parity/tools/`. Dictionary models then take a brighter paint than an
unpainted custom model does: face-on to the sun the reference's default craft
reads median 219 levels across its silhouette where the "default gray" of 136
reads a flat 159, so scryer paints built-ins at 188 — measured through the
pipeline (136 reaches the frame as 159, 200 as 233) rather than derived from the
law, and placed at the middle of the reference's spread (mean 207, max 255)
because a flat plate has one angle where its lattice has several.

A craft's paint is asked for in order, and the first answer that reaches disk is
the one it wears: the image the wire names (`customTexturePath`), then the image
the mesh's own `.mtl` names (`map_Kd`), then a colour — the wire's, else that
material's `Kd`, else the default gray. Two things in that ladder are choices
rather than format trivia. `Ka`, `Ks`, `Ns`, `Ni` and `illum` are read past on
purpose: every mesh here is lit by one measured law, and a file arriving with
its own ambient and specular terms would move a craft away from that measurement
with nothing left checking the result. And a mesh with no `vt` lines is never
painted with an image — every corner of such a mesh reads `uv (0, 0)`, so an
image across it would be one texel — where its colour is still owed and still
applied.

Reading a material file means reading a file. Nothing is downloaded, and nothing
is fetched from a browser: a `.mtl` is opened beside the mesh the world named,
and a texture beside that, which is the same opt-in rule the assets catalog runs
on. Vizard's own model and texture bundles are never read for this; they are
AVT-licensed and stay out of the repository, out of the build, and out of the
frame, which is what `scripts/check_provenance.sh` guards.

Planets then add the light Vizard holds at a limb and a bare Lambert surface
does not: a grazing glow, `strength_body * 2.92 * exp(-dot(n, view) / 0.36)`,
gated on daylight and added in display space with a pale-blue tint. Three
measurements fixed its shape. It belongs to bodies with air — the Moon shows
none, Earth and Mars show 44 and 29 levels at their horizon, in the ratio of the
`strength` numbers Vizard's own body dictionary carries. It is a function of the
view, not of the sun: the same band at sun phases 0, 34 and 80 deg. And it is
composited *inside* the silhouette, not around it — a shell 1.5-6 % larger than
the body reads 0.00 luma in Vizard's frames, so a rim sprite would be wrong
however bright it made the edge. `scryer --no-glow` renders the same world
without it, which is how both probe scripts take their A/B control.

The world has a switch of its own, and it outranks the operator's habit of
drawing the glow anyway: `atmospheresOff` in the first message's settings, where
only `1` means off and `0` and `-1` both leave the atmosphere on.
`tests/parity/tools/atmosphere_switch.sh` flies the three-body world three ways —
nothing switched, `--no-glow`, and the world's own flag — and requires the last
two to agree byte for byte while neither matches the first. A renderer that
parsed the field and ignored it, or never parsed it, fails that.

Everything renders rebased at the camera. `f32` coordinates carry about 2 m
of resolution at 25,000 km — enough to place a planet and not enough to hold
a 3 m mesh together — so model positions reach the shader as offsets from
the camera, computed in `f64`.

## What a frame is held to

`crates/scryer/tests/frame_laws.rs` renders worlds it writes itself — one scene
message each, framed as a scene file and played back through the binary — and
then measures the pixels against facts with another source: the radius of a body
at a range, the direction of the sun, the size of a mesh, the sense of an
attitude, whether a world has air. No image is compared to another renderer's,
no golden picture is committed, and no test boots a simulation.

| law | scene | measured |
| --- | --- | --- |
| a planet is its own size | Earth at 60 000 km, Moon at 20 000 km | 106.0 px and 86.5 px radius, against 107.2 and 87.4 from the body table |
| a mesh is its own size | 30 m × 6 m cuboid at 1 km | 30 × 6 columns, against 30.1 × 6.0 |
| air scatters past the surface | Earth, glow on against `--no-glow` | limb band lifts 19.25 luma where `Material::haze` says 19.23, mid-disc 6.67 against 6.64 |
| rock does not | the same pair on the Moon | 0 of 22 000 pixels differ at all |
| the sun's phase drives the light | Moon at phases 0, 60, 90, 120 deg | 63.8, 33.6, 14.9 predicted from the full frame alone: ratios 0.946, 0.920, 0.933 |
| the sun's side decides which half | half-lit Moon, sun on each flank | day 53.4 against night 7.6, and the halves change places |
| a turned craft is drawn turned | cube hung 10 m along body `+x`, yawed ±90 deg | payload at dx +9.5, then dy +9.5 and −10.5 |
| no sky is black | `skybox` empty against named | peaks at 0 against 210 |
| a craft wears its material's colour | 40 m cube, `Kd 0.9 0.1 0.1`, against the same mesh with no `.mtl` | 255, 33, 33 against 161, 161, 161 over 1600 px |
| `map_Kd` paints over `Kd` | same cube, image line added against removed | 26, 37, 255 against 255, 33, 33 |
| the wire's texture reaches the frame | `customTexturePath`, no material file | 26, 255, 37 against 161, 161, 161 |
| two craft on one mesh keep their paint | same obj named red then blue, 60 m apart | 255, 26, 26 over 1640 px against 26, 26, 255 over 1640 |

Each claim has a control that can break it, and the load-bearing ones were broken
on purpose while they were written. Doubling the haze width in the CPU twin and
leaving the shader alone moves the prediction to 26.8 against a measured 19.3, and
the test fails; the airless body would pass a glow test that was really measuring
the disc's edge. Negating the sun direction in scene assembly fails six of the
nine tests, including the three that look nothing like lighting tests, because a
back-lit Moon drops below the sky threshold and stops being a disc at all.

## Layout

| path                | what                                          |
| ------------------- | --------------------------------------------- |
| `crates/viz-wire`   | protobuf types, wire codec, recorded scene files |
| `crates/scene-core` | renderer-agnostic scene model and math        |
| `crates/scene-assets` | mesh/texture loading and asset manifests    |
| `crates/renderer-vk` | Vulkan (ash) headless renderer               |
| `crates/gui-vk`     | the window: swapchain and egui over the frames  |
| `crates/scene-io`   | obj meshes and primitives, obj read and write |
| `crates/scryer`     | the binary: wire server and flight playback   |
| `assets/`           | vendored scene assets (see `assets/MANIFEST`) |
| `tests/parity`      | Vizard parity harness (below)                 |
| `LICENSES/`         | third-party license inventory                 |

## How it compares with Vizard

`tests/parity/run_parity.sh` runs one deterministic Basilisk world twice —
once against scryer, once against a real Vizard under `Xvfb` — capturing
frames through Basilisk's own `camera.saveImages`, and measures the two legs
against each other on structure: disk silhouette IoU, centroid and radius
agreement, texture phase, the light each holds at the limb, the background a
camera did not ask for, and within-leg determinism. Color legitimately differs
(each renderer ships its own maps), so it is reported. The exit status says only
whether both legs produced frames worth comparing: **this is a report, not a
gate.** Two programs can agree for reasons that say nothing about either frame
law, and disagree for the same reasons, so nothing here decides whether scryer is
right — [the frame laws](#what-a-frame-is-held-to) do that, each against a fact
with an independent source. What the comparison is good for is narrow and real:
it has caught a texture map tipped onto the wrong body axis, an obj imported
through the wrong handedness, and a shading term missing altogether, none of
which any single-renderer measurement could have seen.

```bash
BSK_PYTHON=/path/to/basilisk/python ./tests/parity/run_parity.sh
```

The Vizard leg needs the binary (`orrery`'s `scripts/get_vizard.sh`, or set
`VIZ_DIR`) and port 5556 free. Results land in `target/parity/` as
`parity.json` plus a montage.

Three cameras, three measurements. Two frame Earth, one at nadir and one
obliquely. Both measure the *map*, not just the disk: the land pattern has to
recur where it is drawn, and beat every tipped and mirrored view of itself by a
clear margin. Measured 0.948 (nadir) and 0.932 (oblique), against 0.599 when the
mesh put the texture's pole on the wrong body axis — a defect every other number
here passed at 0.975, because the land mask it used counted 97 % of the disk as
land. The sky is not exempt from the corner measurement: where the reference
renderer leaves the frame corners at zero, scryer has to leave them at zero too,
and `SKY_BOX=milkyway` is how that measurement gets its negative control —
run the world with a sky the cameras never asked for and the corners stop
agreeing.
The third looks down a craft's boresight at a second craft 200 m out carrying
`tests/parity/data/glyph.obj` — an asymmetric model this repo authors, arms of
three different lengths and a vane — so both renderers load the same file in
the same pose and its silhouette is comparable shape for shape. Measured
against Vizard: IoU 0.999, span 93 px against 93 px, centroid 0.02 px apart.
Three is the ceiling, not a choice: Vizard answers three instrument cameras
per batched session, and the fourth and fifth reply with frames that contain
no sky at all.

Disk *size* is measured above a cut taken from each leg's own median disk
brightness, because a fixed one cannot measure size on a textured planet. With
the cut pinned at 12, 16, 20, 25 and 40 levels, the Vizard/scryer radius ratio ran
0.991, 1.005, 1.015, 1.030 and 1.073 — the sign of the disagreement was a
property of the threshold, not of the drawing, and a shading change worth 6
levels of twilight pushed a fixed cut's ratio past the tolerance while the disk
itself had not moved. The relative cut holds to 0.3 % across that shading change
and still catches a real size error: a leg scaled about its own centre is caught
at 2 % on both Earth cameras.

Which axis an obj import should flip is not readable off a boresight view —
projecting along an axis is invariant under reversing it — so
`tests/parity/tools/axis_probe.sh` renders the same model from two views, head
on and 200 m off the axis, and reports IoU per view; `axis_search.py` then
scores all 48 axis-aligned signed transforms of the file against Vizard's own
drawing and prints the ranking. That is where the `y` mirror came from: 0.998
in both views, no other candidate above 0.947 — and the frames still say so,
both programs drawing the file `8.48 x 13.95 m` in one view and `8.34` square in
the other.

One thing that ranking cannot see is a permutation of axes of equal extent: the
glyph's second and third extents are both 8.4 m, so a two-view pair of it is
blind to an importer that turns a file through 120 deg. `tests/parity/tools/
marker_probe.sh` was built for exactly that — bars of 6, 4 and 3 m along the
three axes and a block in one octant, so no turn and no mirror map the shape
onto itself — and it reports a difference the glyph probe cannot: scryer holds
its 4 m bar along the deputy's spin axis where the reference holds its 6 m bar.
The two probes are both on disk and both reproducible, and they have not been
reconciled. Until they are, the loader's single `y` flip stands as measured
against a static model, and it is not claimed to be Vizard's import convention.

Silhouettes say nothing about shading either, so
`tests/parity/tools/light_probe.sh` runs a second world — one white sphere
broadside to the sun, nothing else in frame — and grades luma against incidence
cosine, which the sphere's geometry makes known at every pixel. The value past
the terminator is whatever fill a renderer adds; scryer now reads 88 against
Vizard's 88 and the two curves agree within 4 levels of 255 from there to
saturation. Replaced by the old raw multiply, the same run reports
"unlit face reads 13, Vizard reads 88: no fill light on models" and fails.

Silhouettes and a bare sphere say nothing about an atmosphere either, so the
report also bins luma in three annuli of each leg's own traced disk, with 8
levels allowed between the two programs. Measured before the glow existed: 11.2,
17.2 and 23.1 levels; with it, 0.0, 0.9 and 1.1. Taking the term back out moves
them to 19.7-23.1 — the control, run and recorded, and the reason the term is
not decoration.

`tests/parity/tools/bodies_probe.sh` runs a third world for the same question:
Earth, Mars and the Moon in one frame at 80 deg of sun phase, each through its
own camera, plus a scryer leg rendered with `--no-glow`. The reader measures
that A/B pair directly — the glow has to move a body with air (44 levels on Earth, 29
on Mars) and must not move a pixel of one without — and asserts neither program
draws anything beyond the silhouette, a shell 1.5-6 % larger than the body
reading 0.00 luma in Vizard's frames. Earth then agrees with Vizard to 1.7 levels
in every annulus and Mars to 5.2; the Moon reads 1.65x scryer's brightness
throughout, which is the two programs' lunar maps rather than any shading term,
so the lunar profile is deliberately left out of the comparison and the A/B
pair carries that claim instead.

Where the term's constants come from is `tools/haze_shape_fit.py`: one free
brightness gain per geometry absorbs the map scryer ships instead of Vizard's,
leaving one shape and one constant for every world. It scores a power of
`(1 - mu)` at 1.09 levels rms, a shell path length `1/mu` at 1.19, and the shipped
exponential `exp(-mu / 0.36)` at 0.88; with a whole geometry held out, 1.1-1.8,
and Mars to within 4 levels on the table's own strength of 10. The fit reads the
`--no-glow` leg and refuses to run against a leg that already draws the term,
where the glow hides inside its own fitted gain and the shape collapses to a peak
of 4 levels instead of 44.

## In a real fleet

Everything above grades a world this repo writes. `tests/acceptance/accept_orrery.sh`
flies a world `orrery` writes instead: it brings the yard up with a scenario
unchanged, swaps the process behind the scene socket, and lets the yard's own
exhibits say whether the flight was a world.

```bash
./tests/acceptance/accept_orrery.sh vizard sim/scenarios/camera_ops.toml
./tests/acceptance/accept_orrery.sh scryer sim/scenarios/camera_ops.toml
python3 tests/acceptance/read_ledger.py
```

The swap is not a swap: scryer is what `orrery` runs, with no flag at all. Its
yard stages the generator itself — `scripts/renderer.sh` starts it on the host
(`SCRYER_BIN` points elsewhere if a build lives somewhere else), reads readiness
out of the kernel's socket table, and records the binary's hash, commit and
version where the world can read it. scryer renders offscreen and needs no X
server, and every yard service runs host networking, so the world's dial reaches
it. A leg of the comparison harness flies the reference player the other way:
this harness stages it and tells the yard it owns the socket. Each leg appends
one row to `target/acceptance/ledger.jsonl` — exit codes, the renderer's hash,
frames that physically arrived, the world's trajectory digest, the exhibit's
number — and `read_ledger.py` prints the rows and the readings that must agree.

Measured on `camera_ops.toml`, before the yard was switched over: the yard boots,
the world completes, and the truth check passes behind either renderer, 54 to 57
frames delivered per leg. Behind the switched yard the same flight is the yard's
own ordinary case: `bash scripts/fleet.sh up sim/scenarios/camera_ops.toml`
stages scryer, renders until `down`, and sweeps it.

A renderer must not move the world, and the yard is what says so rather than
scryer grading itself. `orrery`'s bench diagnostic — a `.rate-dump` file at its
root, which every leg arms and unarms — makes the world print the raw
`(sim time, |omega|)` series its trajectory digest hashes. The ledger hashes a
fixed 60-tick prefix of that series and `read_ledger.py` refuses a pair whose
prefixes differ; formation_eye reads `ce796e5e94d6fab3` behind either renderer.
The whole-run digest is recorded but never graded on its own, because a leg
stopped at tick 110 and one stopped at 113 print different digests for that
reason alone (measured on one world: `7f569017` and `99cf9ac3`). Only the fleet
path printed the series until now, so a single-craft scenario answered "physics
not compared"; `orrery`'s single-craft path prints it too now, and two runs of
`camera_snap.toml` agree at `2621548c38af1226` where nudging one rate by 1e-9
reads `de6f5a1fbc9c6e8a` — the reading is capable of failing.
Sight needed one derived scenario, because every shipped `[[camera]]` scenario
declares `sky_box = "black"` and the exhibit answers NOT APPLICABLE on that
declaration before it samples a pixel. With one word changed — `sky_box = ""`, in
a copy under the yard's state directory rather than in place — the exhibit runs
and reports the planet direction derived from pixels against truth: 2.47 degrees
for Vizard, 5.32 for scryer then.

That 5.32 was scryer's, and the yard is what found it. The glow was ruled out
first (`--no-glow` read 5.39 on the same binary), then a build that drew the
planet on a dark background read **0.13 degrees** — forty times better than
scryer's own default and nineteen times better than Vizard. The star panorama was
the error: light laid down exactly where that estimator fits a limb, in a frame
whose camera had asked for no sky at all. So the panorama is opt-in now, and the
yard reads 0.13 degrees with it switched off — the number in "What it draws"
above, measured where it matters rather than argued from a still image.

## License

scryer is MIT (see `LICENSE`).

Scene textures and the sky panorama are CC BY 4.0 from Solar System Scope.
The `vizInterface` schema and the celestial body constants come from
Basilisk, ISC from the Autonomous Vehicle Systems Lab at the University of
Colorado Boulder; see `crates/viz-wire/proto/NOTICE.md` and
`LICENSES/DERIVATIONS.md`. Per-file provenance is in `assets/MANIFEST`, and
`LICENSES/ATTRIBUTION.txt` is the credit text a distribution must carry.

With thanks to Vizard, Basilisk's visualization: scryer implements the
protocol it speaks, and the parity numbers above were measured against its
frames.
