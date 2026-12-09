# scryer

scryer is a headless scene generator for [Basilisk](https://github.com/BASIS-Share/Basilisk)
simulations: it speaks the live `vizProtobufferMessage` wire protocol that
Basilisk's `vizInterface` module uses to drive a scene renderer, renders the
scene with Vulkan on the GPU, and answers image requests with camera views —
the same contract Vizard fulfils, without Unity, without a display, and
without interactive furniture.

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

Scryer never ships or fetches Vizard's AVT-licensed model or texture sets.
An operator who owns them may drop `.obj` files into the `--assets`
directory, keyed by lower-cased stem (`bsksat.obj`, `6usat.obj`, a custom
model's name); an overlay always wins over the stand-in.

An `.obj` is mirrored in `y` on import, which is how Vizard displays one, so
a model file draws the same way in either program. The convention was
measured, not read out of Vizard's source: see `tests/parity/tools/`.
Primitives and procedural stand-ins do not pass through an importer and are
not mirrored.

Craft and planets take their light differently, because Vizard shades them
with two different materials. A planet's map is multiplied straight —
`albedo * (0.05 + max(dot(n, sun), 0))` — while a model is lit in linear light
and re-encoded for display, the round trip a Unity standard material makes,
with an ambient floor of 0.097 and a sun of 1.35. The gap was not subtle: on a
white surface turned broadside to the sun the raw multiply reads 13/255 where
Vizard reads 88, so a bus edge-on to the sun came out charcoal. Both curves
are in `crates/renderer-vk/src/material.rs`, measured by the probe sphere under
`tests/parity/tools/`.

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
and within-leg determinism. Color and sky legitimately differ (each renderer
ships its own assets), so they are reported, not failed.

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

## License

scryer is ISC-licensed (see `LICENSE`). It vendors schema and scene assets
from Basilisk and Vizard, which are ISC-licensed by the Autonomous Vehicle
Systems Lab; provenance for every reused file is recorded in
`assets/MANIFEST` and `LICENSES/`.
