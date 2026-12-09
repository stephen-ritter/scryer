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
within-leg determinism, and for the close-range spacecraft camera the blob's
position and silhouette span. Color and sky legitimately differ (each renderer
ships its own assets), so they are reported, not failed.

```bash
BSK_PYTHON=/path/to/basilisk/python ./tests/parity/run_parity.sh
```

The Vizard leg needs the binary (`orrery`'s `scripts/get_vizard.sh`, or set
`VIZ_DIR`) and port 5556 free. Results land in `target/parity/` as
`parity.json` plus a montage.

## License

scryer is ISC-licensed (see `LICENSE`). It vendors schema and scene assets
from Basilisk and Vizard, which are ISC-licensed by the Autonomous Vehicle
Systems Lab; provenance for every reused file is recorded in
`assets/MANIFEST` and `LICENSES/`.
