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

`docs/PROTOCOL.md` is the full contract as implemented and verified against
the real Basilisk `vizInterface`.

## Layout

| path                | what                                          |
| ------------------- | --------------------------------------------- |
| `crates/viz-wire`   | protobuf types + ZeroMQ wire protocol codec   |
| `crates/scene-core` | renderer-agnostic scene model and math        |
| `crates/scene-assets` | mesh/texture loading and asset manifests    |
| `crates/renderer-vk` | Vulkan (ash) headless renderer               |
| `crates/scene-io`   | `.bin` VizMessage stream reader               |
| `crates/scryer`     | the application binary                        |
| `assets/`           | vendored scene assets (see `assets/MANIFEST`) |
| `LICENSES/`         | third-party license inventory                 |

## License

scryer is ISC-licensed (see `LICENSE`). It vendors schema and scene assets
from Basilisk and Vizard, which are ISC-licensed by the Autonomous Vehicle
Systems Lab; provenance for every reused file is recorded in
`assets/MANIFEST` and `LICENSES/`.
