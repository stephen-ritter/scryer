#!/usr/bin/env bash
# Fly a real orrery camera scenario with scryer as its scene generator, and let
# orrery's own checks grade the result.
#
#   ./tests/acceptance/accept_orrery.sh                       # camera_ops
#   ./tests/acceptance/accept_orrery.sh sim/scenarios/formation_eye.toml
#
# The run is the ordinary one: `bash scripts/fleet.sh up <scenario>` with scryer
# staged by orrery's scripts/renderer.sh, so the staging is covered along with
# the rendering. Each run appends one row to target/acceptance/ledger.jsonl:
#
#   fleet up exit code    or the line where orrery refused to start
#   exhibit exit code     sim.truth_exhibits, run by orrery on orrery's truth
#   frames received       counted in the PNGs the generator was told to keep
#   physics               hash of the first ticks of (sim time, |omega|)
#   fleet down exit code  whether orrery stopped the generator and freed the port
#
# SCRYER_ARGS varies the staged process, so a control run earns a row with zero
# frames; LABEL names the build under test.
#
# Environment:
#   ORRERY_REPO     orrery checkout (default ../orrery)
#   SCRYER_BIN      generator to run (default target/release/scryer)
#   SCRYER_ASSETS   asset directory for that binary (default ./assets)
#   SCRYER_ARGS     extra arguments for the generator, quoted
#   STATE_DIR       orrery's state directory, where it records the generator it
#                   started (default /tmp/opencode, mapped into the world as
#                   /state)
#   LABEL           suffix naming the build under test (default plain)
#   DURATION        passed to orrery (default 600)
#   SETTLE          seconds of running before grading (default 90)
#   EXHIBIT_TIMEOUT seconds before grading is stopped; a stopped run records
#                   rc 124 (default 300)
#   KEEP_FLEET      1 leaves orrery running after grading
set -euo pipefail
cd "$(dirname "$0")/../.."

HERE="$PWD"
ORRERY_REPO="${ORRERY_REPO:-$HERE/../orrery}"
SCRYER_BIN="${SCRYER_BIN:-$HERE/target/release/scryer}"
SCRYER_ASSETS="${SCRYER_ASSETS:-$HERE/assets}"
# orrery's state directory: it holds the record of the generator orrery started,
# which names the binary that drew these frames.
ORRERY_STATE="${STATE_DIR:-/tmp/opencode}"
# A leading "scryer" argument is accepted and ignored.
if [[ "${1:-}" == scryer ]]; then
    shift
fi
SCENARIO="${1:-sim/scenarios/camera_ops.toml}"
LABEL="${LABEL:-plain}"
DURATION="${DURATION:-600}"
SETTLE="${SETTLE:-90}"
EXHIBIT_TIMEOUT="${EXHIBIT_TIMEOUT:-300}"
PORT=5556

die() {
    echo "accept: $*" >&2
    exit 2
}

listening() { ss -tln | grep -qE ":$PORT([[:space:]]|$)"; }

[[ -d "$ORRERY_REPO" ]] || die "no orrery checkout at $ORRERY_REPO"
[[ -x "$SCRYER_BIN" ]] || die "no executable at $SCRYER_BIN (cargo build --release -p scryer)"
SCENARIO="${SCENARIO#./}"
# A derived scenario lives outside the orrery checkout, under $STATE_DIR, which
# orrery maps into the world as /state. Files inside the checkout are never
# edited for a run: whatever is being varied must be visible in the path.
if [[ "$SCENARIO" = /* ]]; then
    RESOLVED="$SCENARIO"
else
    RESOLVED="$ORRERY_REPO/$SCENARIO"
fi
[[ -f "$RESOLVED" ]] || die "no scenario $RESOLVED"
grep -qE '^[[:space:]]*\[\[camera\]\]' "$RESOLVED" ||
    die "$SCENARIO declares no [[camera]]: nothing for a renderer to answer"
if listening; then
    # Stopping a fleet takes seconds (`compose down` has a grace period), so a
    # listener now may belong to a run that is still ending. Wait it out; a
    # listener a minute later belongs to someone else.
    for _ in $(seq 1 40); do
        listening || break
        sleep 1
    done
fi
if listening; then
    echo "accept: tcp/$PORT still has a listener a minute later; retire it first" >&2
    ss -tlnp 2>/dev/null | grep -E ":$PORT([[:space:]]|$)" >&2 || true
    echo "        (pkill -x scryer; docker ps for a stray world)" >&2
    exit 2
fi

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
RUN="$HERE/target/acceptance/$STAMP-$LABEL"
mkdir -p "$RUN/frames"
LEDGER="$HERE/target/acceptance/ledger.jsonl"
WORLD_LOG="$RUN/world.log"
UP_RC=1
EXHIBIT_RC=1
# Written by the stop step below. KEEP_FLEET skips that step, leaving 0.
DOWN_RC=0
WORLD_FOLLOW=""
FRAMES_DUMPED=0
FRAMES_STORED=0

stop_follow() {
    [[ -n "$WORLD_FOLLOW" ]] || return 0
    kill "$WORLD_FOLLOW" 2>/dev/null || true
    WORLD_FOLLOW=""
}

cleanup() {
    local rc=$?
    # The generator is orrery's to stop. A listener left on the socket makes the
    # next run refuse, so the check below is what proves the stop happened.
    if [[ "${KEEP_FLEET:-0}" != 1 ]]; then
        (cd "$ORRERY_REPO" && bash scripts/fleet.sh down >/dev/null 2>&1) || true
    fi
    stop_follow
    if [[ "${RATE_DUMP_OURS:-0}" -eq 1 ]]; then
        rm -f "${RATE_DUMP:-}"
    fi
    if listening; then
        # With KEEP_FLEET=1 a listener is the expected result.
        if [[ "${KEEP_FLEET:-0}" == 1 ]]; then
            echo "accept: tcp/$PORT still answers because KEEP_FLEET=1 - stop it with \`bash scripts/fleet.sh down\` when you are done looking"
        else
            echo "accept: tcp/$PORT still has a listener after this run" >&2
            rc=3
        fi
    fi
    exit $rc
}
trap cleanup EXIT

# The staged generator also keeps every frame it draws, so the frame count is
# taken here rather than reported.
export SCRYER_BIN SCRYER_ASSETS
SCRYER_ARGS="--dump-images $RUN/frames ${SCRYER_ARGS:-}"
export SCRYER_ARGS
echo "accept: orrery stages $SCRYER_BIN on tcp/$PORT (${SCRYER_ARGS#--dump-images "$RUN"/frames })"

# --- the run ----------------------------------------------------------------
# This file at the root of the orrery checkout is its bench diagnostic: the
# world then prints the raw (sim time, |omega|) series its trajectory digest
# hashes. The digest covers the whole run, so runs that stop at different ticks
# are only comparable through a fixed prefix of the printed series.
#
# The first line names who created the file, so one armed by hand - an empty
# file - is found and left where it is.
RATE_DUMP="$ORRERY_REPO/.rate-dump"
RATE_DUMP_MARK="scryer-acceptance"

# Does this file belong to this script? The world only checks that it exists.
rate_dump_is_ours() { [[ "$(head -n 1 "$1" 2>/dev/null)" == "$RATE_DUMP_MARK"* ]]; }

RATE_DUMP_OURS=1
if [[ -e "$RATE_DUMP" ]] && ! rate_dump_is_ours "$RATE_DUMP"; then
    # Armed by hand: leave it in place.
    RATE_DUMP_OURS=0
else
    printf '%s %s\n' "$RATE_DUMP_MARK" "${RUN##*/}" >"$RATE_DUMP"
fi
echo "accept: $(cd "$ORRERY_REPO" && git rev-parse --short HEAD)  scenario $SCENARIO"
(cd "$ORRERY_REPO" && git rev-parse HEAD) >"$RUN/orrery_commit.txt" 2>&1 || true
if (cd "$ORRERY_REPO" &&
    RENDERER=scryer DURATION="$DURATION" \
        bash scripts/fleet.sh up "$RESOLVED") >"$RUN/fleet_up.log" 2>&1; then
    UP_RC=0
else
    UP_RC=$?
    echo "accept: orrery refused to start (rc $UP_RC); its last lines:" >&2
    tail -12 "$RUN/fleet_up.log" >&2
fi

if [[ $UP_RC -eq 0 ]]; then
    # Follow the world's log for the whole run: the digest prints at the tick
    # boundary where `down` ends it, so reading afterwards finds no container.
    docker logs -f orrery-world >"$WORLD_LOG" 2>&1 &
    WORLD_FOLLOW=$!
    # The world's connection to the generator, the camera's estimate and the
    # truth relay all need several render ticks before there is a comparable
    # epoch to sample.
    for ((t = 1; t <= SETTLE; ++t)); do
        sleep 1
        if ((t % 15 == 0)); then
            FRAMES_DUMPED=$(find "$RUN/frames" -name '*.png' | wc -l)
            echo "accept:   t=${t}s  frames our generator kept: $FRAMES_DUMPED"
        fi
    done

    # Copy the generator's log and record while the run is up: `down` removes
    # both. Looked up by scenario name so a different run's record is never read.
    stem="$(basename "$RESOLVED" .toml)"
    for name in json log; do
        cp "$ORRERY_STATE/fleet_${stem}_renderer.${name}" \
            "$RUN/renderer.${name}" 2>/dev/null || true
    done
    python3 -c 'import json,sys
rec = json.load(open(sys.argv[1]))
print(rec["sha256"], rec["binary"])' "$RUN/renderer.json" >"$RUN/renderer_sha256.txt" 2>/dev/null || true
    [[ -s "$RUN/renderer_sha256.txt" ]] ||
        echo "accept: orrery left no generator record for $stem - the ledger will not name the binary that drew these frames" >&2
    # Record whether the world process can see the diagnostic at all: without
    # it there is no physics reading for this run.
    docker exec orrery-world sh -c 'ls -l /work/.rate-dump' >"$RUN/rate_dump_flag.txt" 2>&1 || true
    # Frames the scenario recorded. A [[camera]] writes either on the craft
    # (/cf/img) or on the simulation side (/tmp/cam_store_* in the world
    # container); both places are collected, and a scenario with no recorder
    # leaves nothing in either.
    mkdir -p "$RUN/store"
    FRAMES_STORED=0
    count_png() {
        local found
        found="$(find "$1" -name '*.png' 2>/dev/null | wc -l || true)"
        FRAMES_STORED=$((FRAMES_STORED + ${found:-0}))
    }
    parent="$(awk '/^\[\[camera\]\]/ {inc=1; next} /^\[\[/ {inc=0}
        inc && /^[[:space:]]*parent[[:space:]]*=/ {
            gsub(/.*=[[:space:]]*"?|"?[[:space:]]*$/, ""); print; exit }' "$RESOLVED")"
    container="orrery-${parent:-chief}"
    if docker inspect "$container" >/dev/null 2>&1; then
        echo "$container" >"$RUN/craft.txt"
        docker logs "$container" >"$RUN/craft.log" 2>&1 || true
        docker cp "$container:/cf/img" "$RUN/store" >/dev/null 2>&1 || true
        count_png "$RUN/store/img"
        # The craft's log lines about its camera: a frame count alone cannot
        # tell an unlit sky from a camera that was never commanded.
        grep -iE 'img|frame|opnav|valid|shutter|camera' "$RUN/craft.log" | tail -25 \
            >"$RUN/craft_camera_log.txt" || true
    fi
    for dir in $(docker exec orrery-world sh -c 'ls -d /tmp/cam_store_*' 2>/dev/null); do
        docker cp "orrery-world:$dir" "$RUN/store" >/dev/null 2>&1 || true
        count_png "$RUN/store/$(basename "$dir")"
    done

    echo "accept: grading with orrery's checks (${EXHIBIT_TIMEOUT}s allowed)"
    # Bounded: a generator that draws nothing leaves the grading step waiting
    # for telemetry that never arrives. rc 124 is timeout's own code and is
    # recorded as a hung check rather than a passed one.
    if (cd "$ORRERY_REPO" && ORRERY_SCENARIO="$SCENARIO" \
        timeout "$EXHIBIT_TIMEOUT" uv run python -m sim.truth_exhibits) \
        >"$RUN/exhibit.log" 2>&1; then
        EXHIBIT_RC=0
    else
        EXHIBIT_RC=$?
    fi
    head -40 "$RUN/exhibit.log" || true
    if [[ $EXHIBIT_RC -eq 124 ]]; then
        echo "accept: the exhibit hung for ${EXHIBIT_TIMEOUT}s and was stopped (rc 124)" >&2
    fi
fi

if [[ "${KEEP_FLEET:-0}" != 1 ]]; then
    # `$?` inside the `||` arm is the stop's own status; the
    # `if ! ...; then DOWN_RC=$?` form reads the negated status instead and
    # records 0 whatever happened.
    DOWN_RC=0
    (cd "$ORRERY_REPO" && bash scripts/fleet.sh down) >"$RUN/fleet_down.log" 2>&1 || DOWN_RC=$?
    if [[ $DOWN_RC -ne 0 ]]; then
        # A traced retry names which step of the stop failed; nothing is left
        # running, so the retry itself does nothing.
        (cd "$ORRERY_REPO" && bash -x scripts/fleet.sh down) \
            >"$RUN/fleet_down_trace.log" 2>&1 || true
    fi
    sleep 2 # the digest prints at the boundary the stop causes
fi
stop_follow

FRAMES_DUMPED=$(find "$RUN/frames" -name '*.png' | wc -l)
# The world prints one (tick, |omega|) line per vehicle at the tick boundary;
# the same build on the same world must print the same digits, which
# read_ledger.py compares across rows.
DIGEST="$(grep -oE '([A-Za-z0-9_-]+ )?trajectory sha256 [0-9a-f]{64}' "$WORLD_LOG" 2>/dev/null |
    sort -u | tr '\n' ';' | sed 's/;$//' || true)"

python3 - "$RUN" "$LABEL" "$SCENARIO" "$UP_RC" "$EXHIBIT_RC" "$DOWN_RC" \
    "$FRAMES_DUMPED" "$FRAMES_STORED" "$DIGEST" "$HERE" "$LEDGER" "${SCRYER_ARGS:-}" <<'PY'
import datetime
import hashlib
import json
import pathlib
import re
import sys

run, label, scenario, up, exhibit, down, dumped, stored, digest, here, ledger, args = sys.argv[1:]

RATE_PREFIX_TICKS = 60


def read(name: str) -> str:
    path = pathlib.Path(run) / name
    return path.read_text() if path.exists() else ""


def generator_record(text: str) -> tuple[str | None, str]:
    """The staged generator as orrery recorded it: hash and path.

    One line of `<sha256> <binary>`, written when orrery started the process that
    drew these frames. A row whose path is not the usual build is a control run.
    """
    fields = text.split(maxsplit=1)
    return (fields[0] if fields else None), (fields[1].strip() if len(fields) > 1 else "")


def rate_reading(text: str) -> tuple[str | None, int]:
    """Hash the first ticks of every vehicle's (time, |omega|) series.

    The world prints `RATESERIES <vehicle> <sim time> <rate>` when its bench
    diagnostic is armed. The trajectory digest covers the whole run and so is
    only comparable between runs of equal length; a fixed prefix is not.
    series: dict[str, list[tuple[float, float]]] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 4 or parts[0] != "RATESERIES":
            continue
        series.setdefault(parts[1], []).append((float(parts[2]), float(parts[3])))
    if not series:
        return None, 0
    ticks = min(len(v) for v in series.values())
    canonical = []
    for name in sorted(series):
        ordered = sorted(series[name])[:RATE_PREFIX_TICKS]
        canonical += [f"{name} {t:.6f} {r!r}" for t, r in ordered]
    digest = hashlib.sha256("\n".join(canonical).encode()).hexdigest()[:16]
    return digest, ticks


def los_reading(text: str) -> tuple[float | None, str]:
    """orrery's verdict on the camera, as a number and a word.

    A gap in degrees when the limb finder reports one; None with a note when the
    checks answer NOT APPLICABLE because the scenario declares a sky the camera
    cannot see a planet in.
    gaps = [float(m) for m in re.findall(r"max LOS gap ([0-9.]+) deg", text)]
    if gaps:
        return max(gaps), "measured"
    if "NOT APPLICABLE" in text and "OpNav" in text:
        return None, "not applicable (declared sky)"
    return None, "no reading"


row = {
    "stamp": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    # The ledger's own shape. Rows written before 2026-12-10 recorded
    # fleet_down_rc as a constant 1 (initialised to failure, written only on
    # failure), so the reader must know which rows it may grade on that field.
    "ledger": 2,
    "generator": "scryer",
    "label": label,
    "scenario": scenario,
    "orrery_commit": read("orrery_commit.txt").strip()[:12],
    "renderer_sha256": read("renderer_sha256.txt").split()[:1],
    "renderer_binary": generator_record(read("renderer_sha256.txt"))[1] or None,
    "renderer_args": args,
    "fleet_up_rc": int(up),
    "exhibit_rc": int(exhibit),
    "fleet_down_rc": int(down),
    "frames_dumped": int(dumped),
    "frames_stored": int(stored),
    "digest": digest.strip() or None,
    "rate_prefix": rate_reading(read("world.log"))[0],
    "rate_ticks": rate_reading(read("world.log"))[1],
    "los_deg": los_reading(read("exhibit.log"))[0],
    "los_note": los_reading(read("exhibit.log"))[1],
    "run": str(pathlib.Path(run).relative_to(here)),
}
path = pathlib.Path(ledger)
path.parent.mkdir(parents=True, exist_ok=True)
with path.open("a") as handle:
    handle.write(json.dumps(row) + "\n")
print(json.dumps(row, indent=2))
PY

echo "accept: output in $RUN"
((UP_RC == 0 && EXHIBIT_RC == 0)) || echo "accept: run FAILED (orrery rc $UP_RC, checks rc $EXHIBIT_RC)"
((UP_RC == 0 && EXHIBIT_RC == 0))
