#!/usr/bin/env bash
# Acceptance: one real orrery camera scenario, flown against one renderer,
# graded by orrery's own exhibit rather than by our own pixels.
#
#   ./tests/acceptance/accept_orrery.sh vizard sim/scenarios/camera_ops.toml
#   ./tests/acceptance/accept_orrery.sh scryer sim/scenarios/camera_ops.toml
#
# What changes between the two legs is the process behind tcp/5556. Same
# scenario file, same yard, same Basilisk message stream, same grading. A leg
# records evidence and never argues about it; `read_ledger.py` prints the rows
# side by side.
#
# Evidence per leg: whether the yard booted (or where it refused); the world's
# LOS pair check — a planet direction derived from rendered pixels against
# truth, bounded by the declared field of view (`sim.truth_exhibits`); the
# world's trajectory digest, which a renderer must not move; frames that
# physically arrived (our own dump on a scryer leg, the craft's store on
# either); and the fate of the render socket afterwards, because a renderer
# that outlives its world is a silent stall for the next flight.
#
# Environment:
#   ORRERY_REPO     yard checkout (default ../orrery)
#   SCRYER_BIN      renderer for a scryer leg (default target/release/scryer)
#   SCRYER_ASSETS   asset directory for that binary (default ./assets)
#   SCRYER_ARGS     extra arguments for a variant build, quoted
#   SCRYER_ENV      extra environment for the renderer process, quoted
#                   (the harness's own negative control sets SCRYER_CONTROL)
#   LABEL           suffix naming the build under test (default plain)
#   DURATION        passed to the yard (default 600)
#   SETTLE          seconds of flight before grading (default 90)
#   KEEP_YARD       1 leaves the yard up after grading, for looking
set -euo pipefail
cd "$(dirname "$0")/../.."

HERE="$PWD"
ORRERY_REPO="${ORRERY_REPO:-$HERE/../orrery}"
SCRYER_BIN="${SCRYER_BIN:-$HERE/target/release/scryer}"
SCRYER_ASSETS="${SCRYER_ASSETS:-$HERE/assets}"
LEG="${1:-}"
SCENARIO="${2:-sim/scenarios/camera_ops.toml}"
LABEL="${LABEL:-plain}"
DURATION="${DURATION:-600}"
SETTLE="${SETTLE:-90}"
PORT=5556

die() {
    echo "accept: $*" >&2
    exit 2
}

listening() { ss -tln | grep -qE ":$PORT([[:space:]]|$)"; }

case "$LEG" in
vizard | scryer) ;;
*) die "usage: accept_orrery.sh <vizard|scryer> [scenario]" ;;
esac
[[ -d "$ORRERY_REPO" ]] || die "no orrery checkout at $ORRERY_REPO"
SCENARIO="${SCENARIO#./}"
# A derived scenario lives outside the yard's tree - under $STATE_DIR, which
# orrery's own launcher maps into the world as /state. The yard's files are
# never edited for a measurement: what the leg varies must be visible in the
# path it names.
if [[ "$SCENARIO" = /* ]]; then
    RESOLVED="$SCENARIO"
else
    RESOLVED="$ORRERY_REPO/$SCENARIO"
fi
[[ -f "$RESOLVED" ]] || die "no scenario $RESOLVED"
grep -qE '^[[:space:]]*\[\[camera\]\]' "$RESOLVED" ||
    die "$SCENARIO declares no [[camera]]: nothing for a renderer to answer"
if listening; then
    # The yard's own sweep takes seconds after a leg ends (`compose down` with
    # a grace period), and a leg launched during it sees that renderer still on
    # the port. Wait for the sweep to finish, then name whatever outlives it:
    # a listener a minute later is not a leg in a hurry, it is a squatter, and
    # orrery's own door is right to refuse the flight.
    for _ in $(seq 1 40); do
        listening || break
        sleep 1
    done
fi
if listening; then
    echo "accept: tcp/$PORT still has a listener a minute later; retire it first" >&2
    ss -tlnp 2>/dev/null | grep -E ":$PORT([[:space:]]|$)" >&2 || true
    echo "        (docker ps for a stray camera service; pkill -x scryer)" >&2
    exit 2
fi

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
RUN="$HERE/target/acceptance/$STAMP-$LEG-$LABEL"
mkdir -p "$RUN/frames"
LEDGER="$HERE/target/acceptance/ledger.jsonl"
WORLD_LOG="$RUN/world.log"
UP_RC=1
EXHIBIT_RC=1
DOWN_RC=1
SCRYER_PID=""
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
    # A renderer left on the socket is exactly what the yard's own door refuses
    # to fly through, so the leg that staged one must not do it twice.
    if [[ -n "$SCRYER_PID" ]]; then
        kill "$SCRYER_PID" 2>/dev/null || true
        for _ in $(seq 1 20); do
            kill -0 "$SCRYER_PID" 2>/dev/null || break
            sleep 0.25
        done
        kill -9 "$SCRYER_PID" 2>/dev/null || true
    fi
    if [[ "${KEEP_YARD:-0}" != 1 ]]; then
        (cd "$ORRERY_REPO" && bash scripts/fleet.sh down >/dev/null 2>&1) || true
    fi
    stop_follow
    if [[ "${RATE_DUMP_OURS:-0}" -eq 1 ]]; then
        rm -f "${RATE_DUMP:-}"
    fi
    if listening; then
        echo "accept: tcp/$PORT STILL has a listener after this leg" >&2
        rc=3
    fi
    exit $rc
}
trap cleanup EXIT

# --- the renderer, only for the leg that needs our own ----------------------
# Staged on the host rather than inside the yard's camera service: that service
# is Vizard-shaped (Unity libraries, a licensed read-only unpack, an X server),
# and scryer needs none of it, rendering offscreen. Host staging is sound
# because every yard service runs `network_mode: host`, so the world's dial
# reaches 127.0.0.1:5556 exactly as it reaches Vizard's.
if [[ "$LEG" == scryer ]]; then
    [[ -x "$SCRYER_BIN" ]] || die "no executable at $SCRYER_BIN (cargo build --release -p scryer)"
    sha256sum "$SCRYER_BIN" >"$RUN/renderer_sha256.txt"
    # shellcheck disable=SC2086 # SCRYER_ENV and SCRYER_ARGS are deliberate word lists
    env ${SCRYER_ENV:-} "$SCRYER_BIN" --assets "$SCRYER_ASSETS" --dump-images "$RUN/frames" ${SCRYER_ARGS:-} \
        >"$RUN/scryer.log" 2>&1 &
    SCRYER_PID=$!
    # Watch for the LISTEN socket, never dial it: a probe CONNECTION while the
    # world waits for its greeting poisons the latch (orrery measured that and
    # forbids the probe in its own camera service). The socket appearing proves
    # the bind; a failed bind shows up as the process exiting with its reason.
    for _ in $(seq 1 60); do
        listening && break
        kill -0 "$SCRYER_PID" 2>/dev/null || {
            tail -5 "$RUN/scryer.log" >&2
            die "scryer exited before binding tcp/$PORT"
        }
        sleep 0.25
    done
    listening || die "scryer never bound tcp/$PORT"
    echo "accept: scryer pid $SCRYER_PID on tcp/$PORT (${SCRYER_ARGS:-no extra args})"
fi

# --- the flight -------------------------------------------------------------
# orrery's own bench diagnostic: with this file at the yard's root the world
# prints the raw (sim time, |omega|) series its trajectory digest hashes. The
# digest is over the WHOLE run, so two legs interrupted at different ticks
# print different digests for that reason alone (measured: 113 ticks vs 110,
# digests 7f569017 vs 99cf9ac3, same world). A fixed PREFIX of the printed
# series is what compares. The file is gitignored there and is theirs by
# design; it is removed with the leg, and one that is somebody else's is left
# alone.
#
# Ownership is claimed by NAME, not by absence. Two legs flown back to back
# make absence lie: the second finds the first one's flag, takes it for the
# operator's own, and leaves it armed in the yard indefinitely - measured, when
# a pair flown minutes apart left `.rate-dump` behind and every later fleet
# flight in that checkout printed the raw series. So a flag a leg writes says so
# on its first line, and only that text earns removal. A hand-armed flag is
# empty (`touch`), which is not ours and stays exactly where it was put.
RATE_DUMP="$ORRERY_REPO/.rate-dump"
RATE_DUMP_MARK="scryer-acceptance"

# Is that flag one a leg wrote? The world only asks whether the file exists, so
# the first line is free to carry who wrote it.
rate_dump_is_ours() { [[ "$(head -n 1 "$1" 2>/dev/null)" == "$RATE_DUMP_MARK"* ]]; }

RATE_DUMP_OURS=1
if [[ -e "$RATE_DUMP" ]] && ! rate_dump_is_ours "$RATE_DUMP"; then
    # Armed by hand, by a person who will want it back the way they left it.
    RATE_DUMP_OURS=0
else
    printf '%s %s\n' "$RATE_DUMP_MARK" "${RUN:t}" >"$RATE_DUMP"
fi
echo "accept: $(cd "$ORRERY_REPO" && git rev-parse --short HEAD)  scenario $SCENARIO  leg $LEG"
(cd "$ORRERY_REPO" && git rev-parse HEAD) >"$RUN/orrery_commit.txt" 2>&1 || true
if (cd "$ORRERY_REPO" &&
    RENDERER="$LEG" SCRYER_BIN="$SCRYER_BIN" SCRYER_PID="${SCRYER_PID:-}" DURATION="$DURATION" \
        bash scripts/fleet.sh up "$RESOLVED") >"$RUN/fleet_up.log" 2>&1; then
    UP_RC=0
else
    UP_RC=$?
    echo "accept: the yard refused to come up (rc $UP_RC); its last lines:" >&2
    tail -12 "$RUN/fleet_up.log" >&2
fi

if [[ $UP_RC -eq 0 ]]; then
    # Follow the world's own log for the whole flight: the trajectory digest
    # prints at the tick boundary, which is the moment `down` ends the run -
    # a log read afterwards finds the container already gone (measured).
    docker logs -f orrery-world >"$WORLD_LOG" 2>&1 &
    WORLD_FOLLOW=$!
    # Flight time before grading: the world's dial out to the renderer, the
    # camera's estimate and the truth gateway all need several render ticks
    # before there is a comparable epoch to sample.
    for ((t = 1; t <= SETTLE; ++t)); do
        sleep 1
        if ((t % 15 == 0)); then
            FRAMES_DUMPED=$(find "$RUN/frames" -name '*.png' | wc -l)
            echo "accept:   t=${t}s  frames from our renderer: $FRAMES_DUMPED"
            if [[ -n "$SCRYER_PID" ]] && ! kill -0 "$SCRYER_PID" 2>/dev/null; then
                die "scryer died mid-flight at t=${t}s (see $RUN/scryer.log)"
            fi
        fi
    done

    docker logs orrery-camera >"$RUN/camera.log" 2>&1 || true
    # Is orrery's rate diagnostic visible to the world process? The digest it
    # also prints covers the whole run, so a fixed prefix of the raw series is
    # the only physics reading that compares between legs of different length
    # - and the first legs printed no series, so the flag's visibility is now
    # evidence rather than an assumption.
    docker exec orrery-world sh -c 'ls -l /work/.rate-dump' >"$RUN/rate_dump_flag.txt" 2>&1 || true
    # Every frame the yard itself kept. A scenario picks one of two outlets:
    # camera_ops' camera app records on the CRAFT (/cf/img), formation_eye's
    # camera records on the SIM side (/tmp/cam_store_* in the world container).
    # Both are harvestable, which matters more than tidiness: the yard's store is
    # the only place Vizard's own frames exist for a yard flight, so it is the
    # only way to compare the two renderers at the yard's scale - a sister
    # vehicle's silhouette, say, which is a few dozen pixels and all the signal
    # there is when the declared sky is black.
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
        # The craft's own sentences about its eye: what the shutter did, what
        # the estimator declared. The store count alone cannot tell a dark
        # sky from an uncommanded one.
        grep -iE 'img|frame|opnav|valid|shutter|camera' "$RUN/craft.log" | tail -25 \
            >"$RUN/craft_eye_witness.txt" || true
    fi
    for dir in $(docker exec orrery-world sh -c 'ls -d /tmp/cam_store_*' 2>/dev/null); do
        docker cp "orrery-world:$dir" "$RUN/store" >/dev/null 2>&1 || true
        count_png "$RUN/store/$(basename "$dir")"
    done

    echo "accept: grading with the yard's own exhibit"
    if (cd "$ORRERY_REPO" && ORRERY_SCENARIO="$SCENARIO" \
        uv run python -m sim.truth_exhibits) >"$RUN/exhibit.log" 2>&1; then
        EXHIBIT_RC=0
    else
        EXHIBIT_RC=$?
    fi
    head -40 "$RUN/exhibit.log" || true
fi

if [[ "${KEEP_YARD:-0}" != 1 ]]; then
    (cd "$ORRERY_REPO" && bash scripts/fleet.sh down) >"$RUN/fleet_down.log" 2>&1 || DOWN_RC=$?
    if [[ $DOWN_RC -ne 0 ]]; then
        # The yard was swept either way (the port check at the door of every
        # later leg proves or disproves that); a traced retry says WHICH step
        # of orrery's own sweep refused, instead of leaving an rc with no
        # story. Nothing is left running, so the retry is a no-op sweep.
        (cd "$ORRERY_REPO" && bash -x scripts/fleet.sh down) \
            >"$RUN/fleet_down_trace.log" 2>&1 || true
    fi
    sleep 2 # the digest prints at the boundary the sweep just caused
fi
stop_follow

FRAMES_DUMPED=$(find "$RUN/frames" -name '*.png' | wc -l)
# The digest stream hashes (tick, |omega|): camera traffic must leave it
# untouched, so one scenario under two renderers must print the same digits.
# One line per vehicle, from the world at the tick boundary.
DIGEST="$(grep -oE '([A-Za-z0-9_-]+ )?trajectory sha256 [0-9a-f]{64}' "$WORLD_LOG" 2>/dev/null |
    sort -u | tr '\n' ';' | sed 's/;$//' || true)"

python3 - "$RUN" "$LEG" "$LABEL" "$SCENARIO" "$UP_RC" "$EXHIBIT_RC" "$DOWN_RC" \
    "$FRAMES_DUMPED" "$FRAMES_STORED" "$DIGEST" "$HERE" "$LEDGER" "${SCRYER_ARGS:-}" "${SCRYER_ENV:-}" <<'PY'
import datetime
import hashlib
import json
import pathlib
import re
import sys

run, leg, label, scenario, up, exhibit, down, dumped, stored, digest, here, ledger, args, env = sys.argv[1:]

RATE_PREFIX_TICKS = 60


def read(name: str) -> str:
    path = pathlib.Path(run) / name
    return path.read_text() if path.exists() else ""


def rate_reading(text: str) -> tuple[str | None, int]:
    """A hash of the first ticks of every vehicle's (time, |omega|) series.

    The world prints `RATESERIES <vehicle> <sim time> <rate>` when its bench
    diagnostic is armed. The trajectory digest it also prints covers the WHOLE
    run, so it is only comparable between runs of identical length; a fixed
    prefix is comparable between legs interrupted at different ticks, which is
    what a graded flight is (the exhibit takes as long as the stream needs).
    """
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
    """The yard's own verdict on the eye, as a number and a word.

    `max LOS gap 2.47 deg - derived from light` when the limb finder fixed; the
    exhibit also says NOT APPLICABLE out loud when the plant declares a sky it
    cannot see a planet in, which is a different fact from a measured gap.
    """
    gaps = [float(m) for m in re.findall(r"max LOS gap ([0-9.]+) deg", text)]
    if gaps:
        return max(gaps), "measured"
    if "NOT APPLICABLE" in text and "OpNav" in text:
        return None, "not applicable (declared sky)"
    return None, "no reading"


row = {
    "stamp": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    "leg": leg,
    "label": label,
    "scenario": scenario,
    "orrery_commit": read("orrery_commit.txt").strip()[:12],
    "renderer_sha256": read("renderer_sha256.txt").split()[:1],
    "renderer_args": args,
    "renderer_env": env,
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

echo "accept: evidence in $RUN"
((UP_RC == 0 && EXHIBIT_RC == 0)) || echo "accept: leg FAILED (yard rc $UP_RC, exhibit rc $EXHIBIT_RC)"
((UP_RC == 0 && EXHIBIT_RC == 0))
