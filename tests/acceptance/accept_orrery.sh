#!/usr/bin/env bash
# Acceptance: one real orrery camera scenario, flown by the yard, graded by the
# yard's own exhibit rather than by our own pixels.
#
#   ./tests/acceptance/accept_orrery.sh                       # camera_ops
#   ./tests/acceptance/accept_orrery.sh sim/scenarios/formation_eye.toml
#
# This is the flight an operator flies: `bash scripts/fleet.sh up <scenario>`
# with scryer staged beside it by the yard's own scripts/renderer.sh. So the leg
# measures the staging as well as the rendering, and the record the yard writes
# names the binary that drew the frames - a better witness than a hash this
# harness computed for a path it was told to use.
#
# There is no second renderer here and no comparison against one. What a leg
# records, and what `read_ledger.py` then holds up:
#
#   the yard booted            or the line where its door refused
#   the yard's verdict         sim.truth_exhibits, run by orrery, on orrery's truth
#   frames that arrived        counted in the PNGs our generator was told to keep
#   the world's physics        a hash of the first ticks of (sim time, |omega|),
#                              which the same build flown twice must print the same
#   the sweep                  the yard took its generator down and freed the port
#
# A reading that cannot fail is not evidence, so the negative control is part of
# the harness: SCRYER_ARGS with a flag that stops the generator drawing earns a
# row with zero frames, and `read_ledger.py` says out loud whether the zero
# arrived. LABEL names the build under test so the rows tell that story apart.
#
# Environment:
#   ORRERY_REPO     yard checkout (default ../orrery)
#   SCRYER_BIN      generator to fly (default target/release/scryer)
#   SCRYER_ASSETS   asset directory for that binary (default ./assets)
#   SCRYER_ARGS     extra arguments for the generator, quoted - they reach the
#                   process the yard stages, which is how a control build is flown
#   STATE_DIR       the yard's state directory, where it leaves the record of the
#                   generator it staged (default /tmp/opencode, what orrery maps
#                   into its world as /state)
#   LABEL           suffix naming the build under test (default plain)
#   DURATION        passed to the yard (default 600)
#   SETTLE          seconds of flight before grading (default 90)
#   EXHIBIT_TIMEOUT seconds before the grading step is stopped (default 300). A
#                   generator that draws nothing leaves the exhibit waiting for a
#                   stream that never comes - measured, the control flight hung
#                   there until this harness's own outer timeout killed it,
#                   which lost the row. A grading step that never returns is
#                   itself a reading, so it is stopped and recorded as rc 124.
#   KEEP_YARD       1 leaves the yard up after grading, for looking
set -euo pipefail
cd "$(dirname "$0")/../.."

HERE="$PWD"
ORRERY_REPO="${ORRERY_REPO:-$HERE/../orrery}"
SCRYER_BIN="${SCRYER_BIN:-$HERE/target/release/scryer}"
SCRYER_ASSETS="${SCRYER_ASSETS:-$HERE/assets}"
# The yard's own state directory: where it leaves the record of the generator it
# staged, which is the only witness of WHICH binary drew this flight's frames.
ORRERY_STATE="${STATE_DIR:-/tmp/opencode}"
# The leg used to be named on the command line, because there were two of them.
# There is one now; the old first argument is accepted and ignored rather than
# read as a scenario.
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
# A derived scenario lives outside the yard's tree - under $STATE_DIR, which
# orrery's own launcher maps into the world as /state. The yard's files are
# never edited for a measurement: what a flight varies must be visible in the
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
    # The yard's own sweep takes seconds after a flight ends (`compose down` with
    # a grace period), and a leg launched during it sees that generator still on
    # the port. Wait for the sweep to finish, then name whatever outlives it: a
    # listener a minute later is not a leg in a hurry, it is a squatter, and
    # orrery's own door is right to refuse the flight.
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
# Nothing has failed to sweep yet. The sweep below writes the reading; KEEP_YARD
# skips the sweep, and 0 there says exactly that - no failure, by request.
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
    # Nothing here is ours to kill: the yard staged the generator, so the check
    # below is what proves the yard really took it down. A renderer left on the
    # socket is exactly what the yard's own door refuses to fly through, and this
    # harness must not be the thing that puts one there.
    if [[ "${KEEP_YARD:-0}" != 1 ]]; then
        (cd "$ORRERY_REPO" && bash scripts/fleet.sh down >/dev/null 2>&1) || true
    fi
    stop_follow
    if [[ "${RATE_DUMP_OURS:-0}" -eq 1 ]]; then
        rm -f "${RATE_DUMP:-}"
    fi
    if listening; then
        # A flight that was told to stay up is the one flight where a listener is
        # the point, not the leak.
        if [[ "${KEEP_YARD:-0}" == 1 ]]; then
            echo "accept: tcp/$PORT still answers because KEEP_YARD=1 - sweep it with \`bash scripts/fleet.sh down\` when you are done looking"
        else
            echo "accept: tcp/$PORT STILL has a listener after this leg" >&2
            rc=3
        fi
    fi
    exit $rc
}
trap cleanup EXIT

# What the staged generator does beyond binding the socket: keep every frame it
# draws, so "frames that physically arrived" stays a reading this harness takes
# for itself rather than one it is told.
export SCRYER_BIN SCRYER_ASSETS
SCRYER_ARGS="--dump-images $RUN/frames ${SCRYER_ARGS:-}"
export SCRYER_ARGS
echo "accept: the yard stages $SCRYER_BIN on tcp/$PORT (${SCRYER_ARGS#--dump-images "$RUN"/frames })"

# --- the flight -------------------------------------------------------------
# orrery's own bench diagnostic: with this file at the yard's root the world
# prints the raw (sim time, |omega|) series its trajectory digest hashes. The
# digest is over the WHOLE run, so two flights interrupted at different ticks
# print different digests for that reason alone (measured: 113 ticks vs 110,
# digests 7f569017 vs 99cf9ac3, same world). A fixed PREFIX of the printed
# series is what compares. The file is gitignored there and is theirs by
# design; it is removed with the leg, and one that is somebody else's is left
# alone.
#
# Ownership is claimed by NAME, not by absence. Two flights back to back make
# absence lie: the second finds the first one's flag, takes it for the
# operator's own, and leaves it armed in the yard indefinitely - measured, when
# a pair flown minutes apart left `.rate-dump` behind and every later fleet
# flight in that checkout printed the raw series. So a flag this harness writes
# says so on its first line, and only that text earns removal. A hand-armed flag
# is empty (`touch`), which is not ours and stays exactly where it was put.
RATE_DUMP="$ORRERY_REPO/.rate-dump"
RATE_DUMP_MARK="scryer-acceptance"

# Is that flag one this harness wrote? The world only asks whether the file
# exists, so the first line is free to carry who wrote it.
rate_dump_is_ours() { [[ "$(head -n 1 "$1" 2>/dev/null)" == "$RATE_DUMP_MARK"* ]]; }

RATE_DUMP_OURS=1
if [[ -e "$RATE_DUMP" ]] && ! rate_dump_is_ours "$RATE_DUMP"; then
    # Armed by hand, by a person who will want it back the way they left it.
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
            echo "accept:   t=${t}s  frames our generator kept: $FRAMES_DUMPED"
        fi
    done

    # The generator's own words, and its certificate. Both live in the yard's
    # state directory: the log it was started with, and the record naming the
    # binary, commit and hash that drew these frames. They are copied HERE, while
    # the flight is up, because `down` takes the record away with the process.
    # Looked up by this scenario's stem, never "the newest file": reading another
    # flight's record would certify the wrong generator.
    stem="$(basename "$RESOLVED" .toml)"
    for name in json log; do
        cp "$ORRERY_STATE/fleet_${stem}_renderer.${name}" \
            "$RUN/renderer.${name}" 2>/dev/null || true
    done
    python3 -c 'import json,sys
rec = json.load(open(sys.argv[1]))
print(rec["sha256"], rec["binary"])' "$RUN/renderer.json" >"$RUN/renderer_sha256.txt" 2>/dev/null || true
    [[ -s "$RUN/renderer_sha256.txt" ]] ||
        echo "accept: the yard left no renderer record for $stem - the ledger will not say which binary drew these frames" >&2
    # Is orrery's rate diagnostic visible to the world process? The digest it
    # also prints covers the whole run, so a fixed prefix of the raw series is
    # the only physics reading that compares between flights of different length
    # - and the first flights printed no series at all, so the flag's visibility
    # is evidence here rather than an assumption.
    docker exec orrery-world sh -c 'ls -l /work/.rate-dump' >"$RUN/rate_dump_flag.txt" 2>&1 || true
    # Every frame the yard itself kept. A scenario picks one of two outlets:
    # camera_ops' camera app records on the CRAFT (/cf/img), formation_eye's
    # camera records on the SIM side (/tmp/cam_store_* in the world container).
    # Both are harvested because a scenario's choice is not this harness's
    # business: what matters is that a world which records leaves evidence of it,
    # and a world that declares no recorder does not.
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

    echo "accept: grading with the yard's own exhibit (${EXHIBIT_TIMEOUT}s allowed)"
    # `timeout` rather than a bare call: behind a generator that draws nothing,
    # the exhibit waits for a telemetry stream that never arrives, and the whole
    # leg died with no row written (measured). 124 is timeout's own code, so the
    # ledger can say the grading step hung instead of pretending it was graded.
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

if [[ "${KEEP_YARD:-0}" != 1 ]]; then
    # The sweep's rc is a READING, and it used to be initialised to 1 and written
    # only on failure: every row in the ledger since that file began claims
    # `fleet_down_rc: 1`, clean sweeps included. A reading that reports one number
    # whatever happened cannot fail, and this sweep is the very thing the harness
    # exists to catch - a renderer left on the socket answers the next flight's
    # dial with a deaf scene. `$?` inside the `||` arm IS the sweep's own status;
    # the `if ! ...; then DOWN_RC=$?` form reads the NEGATED status instead and
    # records 0 whatever happened (measured against a stub that always fails).
    DOWN_RC=0
    (cd "$ORRERY_REPO" && bash scripts/fleet.sh down) >"$RUN/fleet_down.log" 2>&1 || DOWN_RC=$?
    if [[ $DOWN_RC -ne 0 ]]; then
        # A traced retry says WHICH step of orrery's own sweep refused, instead of
        # leaving an rc with no story. Nothing is left running, so the retry is a
        # no-op sweep.
        (cd "$ORRERY_REPO" && bash -x scripts/fleet.sh down) \
            >"$RUN/fleet_down_trace.log" 2>&1 || true
    fi
    sleep 2 # the digest prints at the boundary the sweep just caused
fi
stop_follow

FRAMES_DUMPED=$(find "$RUN/frames" -name '*.png' | wc -l)
# The digest stream hashes (tick, |omega|): one line per vehicle, printed by the
# world at the tick boundary. The same build flying the same world must print the
# same digits, which is what `read_ledger.py` checks across rows.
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


def witness(text: str) -> tuple[str | None, str]:
    """The staged generator as the YARD recorded it: its hash and its path.

    One line from `renderer_sha256.txt`, `<sha256> <binary>`: the certificate the
    yard writes when it starts the process that drew these frames. A row whose
    path is not the ordinary release build is a control by construction, so the
    pair is worth more than the hash alone.
    """
    fields = text.split(maxsplit=1)
    return (fields[0] if fields else None), (fields[1].strip() if len(fields) > 1 else "")


def rate_reading(text: str) -> tuple[str | None, int]:
    """A hash of the first ticks of every vehicle's (time, |omega|) series.

    The world prints `RATESERIES <vehicle> <sim time> <rate>` when its bench
    diagnostic is armed. The trajectory digest it also prints covers the WHOLE
    run, so it is only comparable between runs of identical length; a fixed
    prefix is comparable between flights interrupted at different ticks, which is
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
    # The ledger's own shape. Rows written before 2026-12-10 recorded
    # fleet_down_rc as a constant 1 (initialised to failure, written only on
    # failure), so the reader must know which rows it may grade on that field.
    "ledger": 2,
    "generator": "scryer",
    "label": label,
    "scenario": scenario,
    "orrery_commit": read("orrery_commit.txt").strip()[:12],
    "renderer_sha256": read("renderer_sha256.txt").split()[:1],
    "renderer_binary": witness(read("renderer_sha256.txt"))[1] or None,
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

echo "accept: evidence in $RUN"
((UP_RC == 0 && EXHIBIT_RC == 0)) || echo "accept: leg FAILED (yard rc $UP_RC, exhibit rc $EXHIBIT_RC)"
((UP_RC == 0 && EXHIBIT_RC == 0))
