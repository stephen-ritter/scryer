# Scene-file fixtures

A fixture here is a scene file written by Basilisk's own file mode: the same
`VizMessage` protobufs the live socket carries, each framed by a varint length.
`tests/replay.rs` plays them back through the renderer, which is what lets a test
hold a real 20-second flight — real ephemeris, a real camera configuration — with
no simulation, no socket and no second machine involved.

## `camera_record_20s.bin`

200 records, sim time 0.1 s to 20 s, one camera (id 1 on `chief`, 512×512, sky
`black`), the Earth in frame. Recorded from orrery's `camera_record.toml`
scenario on Basilisk 2.12.2; the sidecar
[`camera_record_20s.manifest.json`](camera_record_20s.manifest.json) carries the
hash, the world's identity and the command that regenerates it.

**What is inside**: body states, craft states, camera configuration. **What is
not**: images, and no texture, model or sky file from any renderer bundle. A
recording names bodies, not files on somebody's disk — `strings` over the file
shows the names `chief` and `earth` and nothing that looks like an asset path.
That is what keeps this fixture inside the provenance rule that ships no
third-party scene assets (`scripts/check_provenance.sh`), and it is worth
re-checking if the scenario it came from ever grows a custom model.

**Why commit bytes at all**: a scene file cannot drift, needs nothing installed
to read, and when a test fails you can diff the scene without re-flying anything.
115 KB buys that. The sidecar exists because a scene file decodes against the
protobuf schema of its era — when orrery's Basilisk moves, regenerate rather
than guess.

## Adding one

Prefer the smallest window that carries what the test needs, and record it from a
scenario that already exists. A truncated or holey file is worth more than a
pristine one if the test is about reading damage — `vizInterface`'s headless
camera path sometimes writes a record's length prefix without its body, and a
reader that dies on the first hole loses the whole flight. To make one, boot any
renderer on port 5556 and run the world with `--viz-record`:

```bash
cargo build --release -p scryer && ./target/release/scryer &
cd ../orrery
uv run python -m sim.forge_scenario --scenario sim/scenarios/<name>.toml \
    --viz-record /tmp/<name>.bin
```

Then add a sidecar naming the scenario, the Basilisk version and the orrery commit
before committing the file.
