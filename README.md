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
scryer --dump-images /tmp/frames   # save every rendered PNG (debug/parity)
scryer --no-glow              # draw planets without the limb glow (A/B control)
```

The process needs no X11/Wayland session; it uses Vulkan offscreen rendering
only.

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
maps) under the scene's sun direction, over an equirectangular sky panorama.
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
`tests/parity/tools/`.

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

Everything renders rebased at the camera. `f32` coordinates carry about 2 m
of resolution at 25,000 km — enough to place a planet and not enough to hold
a 3 m mesh together — so model positions reach the shader as offsets from
the camera, computed in `f64`.

## Layout

| path                | what                                          |
| ------------------- | --------------------------------------------- |
| `crates/viz-wire`   | protobuf types + ZeroMQ wire protocol codec   |
| `crates/scene-core` | renderer-agnostic scene model and math        |
| `crates/scene-assets` | mesh/texture loading and asset manifests    |
| `crates/renderer-vk` | Vulkan (ash) headless renderer               |
| `crates/scene-io`   | obj meshes, primitives, `.bin` stream reader  |
| `crates/scryer`     | the application binary                        |
| `assets/`           | vendored scene assets (see `assets/MANIFEST`) |
| `tests/parity`      | Vizard parity harness (below)                 |
| `LICENSES/`         | third-party license inventory                 |

## Parity against Vizard

`tests/parity/run_parity.sh` runs one deterministic Basilisk world twice —
once against scryer, once against a real Vizard under `Xvfb` — capturing
frames through Basilisk's own `camera.saveImages`, and grades the two legs on
structure: disk silhouette IoU, centroid and radius agreement, texture phase,
the light each holds at the limb, and within-leg determinism. Color and sky
legitimately differ (each renderer ships its own assets), so they are reported,
not failed.

```bash
BSK_PYTHON=/path/to/basilisk/python ./tests/parity/run_parity.sh
```

The Vizard leg needs the binary (`orrery`'s `scripts/get_vizard.sh`, or set
`VIZ_DIR`) and port 5556 free. Results land in `target/parity/` as
`parity.json` plus a montage.

Three cameras, three grades. Two frame Earth, one at nadir and one obliquely.
Both grade the *map*, not just the disk: the land pattern has to recur where it
is drawn, and beat every tipped and mirrored view of itself by a clear margin.
Measured 0.948 (nadir) and 0.932 (oblique), against 0.599 when the mesh put the
texture's pole on the wrong body axis — a defect every other metric in this
file passed at 0.975, because the land mask it used counted 97 % of the disk as
land.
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
in both views, no other candidate above 0.947.

Silhouettes say nothing about shading either, so
`tests/parity/tools/light_probe.sh` runs a second world — one white sphere
broadside to the sun, nothing else in frame — and grades luma against incidence
cosine, which the sphere's geometry makes known at every pixel. The value past
the terminator is whatever fill a renderer adds; scryer now reads 88 against
Vizard's 88 and the two curves agree within 4 levels of 255 from there to
saturation. Replaced by the old raw multiply, the same run reports
"unlit face reads 13, Vizard reads 88: no fill light on models" and fails.

Silhouettes and a bare sphere say nothing about an atmosphere either, so the
graded run also bins luma in three annuli of each leg's own traced disk and
requires the two programs to agree within 8 levels in each. Measured on the
graded frames: 11.2, 17.2 and 23.1 levels out before the glow existed, 0.0, 0.9
and 1.1 with it. Removing the term again fails the run by 19.7 to 23.1 levels —
the gate's negative control, run and recorded.

`tests/parity/tools/bodies_probe.sh` runs a third world for the same question:
Earth, Mars and the Moon in one frame at 80 deg of sun phase, each through its
own camera, plus a scryer leg rendered with `--no-glow`. The reader grades that
A/B pair directly — the glow has to move a body with air (44 levels on Earth, 29
on Mars) and must not move a pixel of one without — and asserts neither program
draws anything beyond the silhouette, a shell 1.5-6 % larger than the body
reading 0.00 luma in Vizard's frames. Earth then agrees with Vizard to 1.7 levels
in every annulus and Mars to 5.2; the Moon reads 1.65x scryer's brightness
throughout, which is the two programs' lunar maps rather than any shading term,
so the lunar profile is deliberately not gated and the A/B pair carries that
claim instead.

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

The swap is one environment variable in the yard (`RENDERER=scryer`, with
`SCRYER_BIN` and the live `SCRYER_PID`), because scryer renders offscreen and
needs no X server and every yard service runs host networking, so the world's
dial reaches it exactly as it reaches the other renderer. Each leg appends one
row to `target/acceptance/ledger.jsonl` — exit codes, the renderer's hash, frames
that physically arrived, the world's trajectory digest, the exhibit's number —
and `read_ledger.py` prints the rows and the readings that must agree.

Measured on `camera_ops.toml`: the yard boots, the world completes, and the
truth check passes behind either renderer, 54 to 56 frames delivered per leg.
Sight needed one derived scenario, because every shipped `[[camera]]` scenario
declares `sky_box = "black"` and the limb exhibit answers NOT APPLICABLE on that
declaration before it samples a pixel. With one word changed — `sky_box = ""`, in
a copy under the yard's state directory rather than in place — the exhibit runs
and reports the planet direction derived from pixels against truth: 2.47 and 2.48
degrees for Vizard, 5.32 and 5.32 for scryer, against a bound of 1.01 times the
declared 50 degree field of view. The glow is not that difference: the same build
with `--no-glow` reads 5.39. The remaining cause is not named yet, and the disk
placement parity already measures to well under a pixel rules the obvious one
out.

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
