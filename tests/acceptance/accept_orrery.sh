#!/usr/bin/env bash
# Run an orrery camera scenario with scryer as its renderer and orrery's checks
# on the result, appending one row to target/acceptance/ledger.jsonl.
#
#   ./tests/acceptance/accept_orrery.sh                       # camera_ops
#   ./tests/acceptance/accept_orrery.sh sim/scenarios/formation_eye.toml
#
# Each row records the `fleet.sh up`, check and `fleet.sh down` exit codes, the
# frames kept, and a hash of the first ticks of (sim time, |omega|).
#
# Environment:
#   ORRERY_REPO     orrery checkout (default ../orrery)
#   SCRYER_BIN      renderer to run (default target/release/scryer)
#   SCRYER_ASSETS   asset directory for that binary (default ./assets)
#   SCRYER_ARGS     extra renderer arguments, quoted; use one that stops drawing
#                   for a control run
#   STATE_DIR       orrery's state directory (default /tmp/opencode, /state in
#                   the world container)
#   LABEL           suffix naming the build under test (default plain)
#   DURATION        passed to orrery (default 600)
#   SETTLE          seconds to run before the checks (default 90)
#   EXHIBIT_TIMEOUT seconds before the checks are stopped with rc 124 (default 300)
#   KEEP_FLEET      1 leaves orrery running afterwards
set -euo pipefail
cd "$(dirname "$0")/../.."

HERE="$PWD"
ORRERY_REPO="${ORRERY_REPO:-$HERE/../orrery}"
SCRYER_BIN="${SCRYER_BIN:-$HERE/target/release/scryer}"
SCRYER_ASSETS="${SCRYER_ASSETS:-$HERE/assets}"
# Holds orrery's record of the renderer binary it started.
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
# An absolute path names a scenario outside the checkout, such as under $STATE_DIR.
if [[ "$SCENARIO" = /* ]]; then
    RESOLVED="$SCENARIO"
else
    RESOLVED="$ORRERY_REPO/$SCENARIO"
fi
[[ -f "$RESOLVED" ]] || die "no scenario $RESOLVED"
grep -qE '^[[:space:]]*\[\[camera\]\]' "$RESOLVED" ||
    die "$SCENARIO declares no [[camera]]: nothing for a renderer to answer"
if listening; then
    # A previous run may be shutting down; wait for it.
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
# Stays 0 when KEEP_FLEET skips the stop step.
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
    # orrery stops the renderer; a listener left on the port fails the run.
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

# The renderer writes every frame it draws, so frames are counted here.
export SCRYER_BIN SCRYER_ASSETS
SCRYER_ARGS="--dump-images $RUN/frames ${SCRYER_ARGS:-}"
export SCRYER_ARGS
echo "accept: orrery stages $SCRYER_BIN on tcp/$PORT (${SCRYER_ARGS#--dump-images "$RUN"/frames })"

# --- the run ----------------------------------------------------------------
# While this file exists in the orrery checkout, the world prints its raw
# (sim time, |omega|) series. Its first line marks it as created here, so a
# file created by hand is left in place.
RATE_DUMP="$ORRERY_REPO/.rate-dump"
RATE_DUMP_MARK="scryer-acceptance"

rate_dump_is_ours() { [[ "$(head -n 1 "$1" 2>/dev/null)" == "$RATE_DUMP_MARK"* ]]; }

RATE_DUMP_OURS=1
if [[ -e "$RATE_DUMP" ]] && ! rate_dump_is_ours "$RATE_DUMP"; then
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
    # Follow the log for the whole run: the digest prints during `down`, which removes the container.
    docker logs -f orrery-world >"$WORLD_LOG" 2>&1 &
    WORLD_FOLLOW=$!
    # Let several render ticks pass before sampling.
    for ((t = 1; t <= SETTLE; ++t)); do
        sleep 1
        if ((t % 15 == 0)); then
            FRAMES_DUMPED=$(find "$RUN/frames" -name '*.png' | wc -l)
            echo "accept:   t=${t}s  frames our generator kept: $FRAMES_DUMPED"
        fi
    done

    # Copy the renderer's log and record before `down` removes them.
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
    # Record whether the world container can see the rate-dump file.
    docker exec orrery-world sh -c 'ls -l /work/.rate-dump' >"$RUN/rate_dump_flag.txt" 2>&1 || true
    # Collect frames stored by the flight software (/cf/img) and by the world
    # container (/tmp/cam_store_*).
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
        # Camera log lines tell an unlit sky from a camera never commanded.
        grep -iE 'img|frame|opnav|valid|shutter|camera' "$RUN/craft.log" | tail -25 \
            >"$RUN/craft_camera_log.txt" || true
    fi
    for dir in $(docker exec orrery-world sh -c 'ls -d /tmp/cam_store_*' 2>/dev/null); do
        docker cp "orrery-world:$dir" "$RUN/store" >/dev/null 2>&1 || true
        count_png "$RUN/store/$(basename "$dir")"
    done

    echo "accept: grading with orrery's checks (${EXHIBIT_TIMEOUT}s allowed)"
    # Without frames the checks wait forever; timeout(1) exits 124.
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
    # `|| DOWN_RC=$?` keeps the real status; `if ! ...` would record 0.
    DOWN_RC=0
    (cd "$ORRERY_REPO" && bash scripts/fleet.sh down) >"$RUN/fleet_down.log" 2>&1 || DOWN_RC=$?
    if [[ $DOWN_RC -ne 0 ]]; then
        # Retry with tracing to show which step failed.
        (cd "$ORRERY_REPO" && bash -x scripts/fleet.sh down) \
            >"$RUN/fleet_down_trace.log" 2>&1 || true
    fi
    sleep 2 # the digest prints at the boundary the stop causes
fi
stop_follow

FRAMES_DUMPED=$(find "$RUN/frames" -name '*.png' | wc -l)
# Trajectory digests printed by the world, compared across rows by read_ledger.py.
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
    """The renderer's sha256 and path from orrery's `<sha256> <binary>` record."""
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
    # Row format version; format 1 recorded fleet_down_rc unreliably.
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
