# Scene-file fixtures

Each fixture is a scene file written by Basilisk's file mode: the same
`VizMessage` protobufs the live socket carries, each framed by a varint length.
`tests/replay.rs` plays them through the renderer, so a test can use a real run
(real ephemeris, a real camera configuration) without a simulation or a socket.

## `camera_record_20s.bin`

200 records, sim time 0.1 s to 20 s, one camera (id 1 on `chief`, 512×512, sky
`black`), the Earth in frame. Recorded from orrery's `camera_record.toml`
scenario on Basilisk 2.12.2; the sidecar
[`camera_record_20s.manifest.json`](camera_record_20s.manifest.json) carries the
hash, the simulation's identity and the command that regenerates it.

The file holds body states, spacecraft states and camera configuration. It holds
no images and names no asset files, which keeps it within the provenance rule in
`scripts/check_provenance.sh`. Re-check that if the source scenario gains a
custom model.

A scene file decodes against the protobuf schema of the Basilisk version that
wrote it: when orrery's Basilisk version changes, regenerate the fixture.

## Adding one

Record the shortest window the test needs, from an existing scenario. To make
one, start a renderer on port 5556 and run the simulation with `--viz-record`:

```bash
cargo build --release -p scryer && ./target/release/scryer &
cd ../orrery
uv run python -m sim.forge_scenario --scenario sim/scenarios/<name>.toml \
    --viz-record /tmp/<name>.bin
```

Add a sidecar naming the scenario, the Basilisk version and the orrery commit
before committing the file.
