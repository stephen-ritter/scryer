#!/usr/bin/env python3
"""Print the acceptance ledger: one real scenario, flown by the yard, graded there.

Rows come from ``accept_orrery.sh`` (one JSON object per line, under
``target/acceptance/``). There is one generator and no comparison against
another, so the readings that carry weight are these, and each can fail:

* the yard booted, the yard's own exhibit passed, and the yard swept its
  generator afterwards - three exit codes, three ways to be wrong;
* frames physically arrived, counted in the PNGs the generator was told to keep;
* the world's physics, as a hash of the first ticks of every vehicle's
  (sim time, |omega|) series: the same build on the same world flown twice must
  print the same digits, and if it does not, something in this program moved the
  world it was only supposed to draw;
* the negative control, which is the row flown with an argument that stops the
  generator drawing. It must show zero frames. If a zero never appears anywhere
  in the ledger, "frames arrived" is a reading nobody has ever seen fail.

    python3 tests/acceptance/read_ledger.py [ledger.jsonl]
"""

from __future__ import annotations

import json
import pathlib
import re
import sys

COLUMNS = (
    "stamp",
    "label",
    "scenario",
    "fleet_up_rc",
    "exhibit_rc",
    "fleet_down_rc",
    "frames_dumped",
    "los_deg",
    "rate_prefix",
)

# Rows written before a field existed are still evidence, so a missing key reads
# as "not measured" - never as a crash, and never as a zero that would pass for
# a measurement.
DEFAULTS = {
    "ledger": 1,
    "generator": "unknown",
    "label": "plain",
    "los_deg": None,
    "los_note": "field not recorded for this row",
    "rate_prefix": None,
    "rate_ticks": 0,
    "frames_dumped": 0,
    "frames_stored": 0,
    "fleet_down_rc": 0,
    "renderer_sha256": [],
    "renderer_binary": None,
    "renderer_args": "",
}


def load(path: pathlib.Path) -> list[dict[str, object]]:
    """Every row in the ledger, defaulted over ``DEFAULTS``."""
    rows = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    for row in rows:
        for key, blank in DEFAULTS.items():
            row.setdefault(key, blank)
    return rows


def build_key(row: dict[str, object]) -> tuple[str, str, str, str]:
    """What identifies the thing flown: world, yard commit, binary, arguments.

    Two rows with the same key are the same flight repeated, which is the only
    pair whose physics readings MUST agree. Anything else is a different
    experiment and gets compared with nothing. The frame-dump path is stripped
    out of the arguments before comparing: every flight dumps into a directory
    named for its own timestamp, so the raw string differs on every row and would
    make every key unique - a grouping that can never disagree is not a law.
    """
    sha = str(row["renderer_sha256"][0][:12]) if row["renderer_sha256"] else "unknown"
    args = re.sub(r"--dump-images\s+\S+", "", str(row["renderer_args"])).strip()
    return (str(row["scenario"]), str(row["orrery_commit"]), sha, args)


def verdict(rows: list[dict[str, object]]) -> list[str]:
    """What the ledger says about the flights it holds."""
    out = []

    # 1. Every row on its own terms.
    legacy = 0
    for row in rows:
        fails = []
        if row["fleet_up_rc"] != 0:
            fails.append(f"the yard refused to boot (rc {row['fleet_up_rc']})")
        if row["exhibit_rc"] != 0:
            if int(row["exhibit_rc"]) == 124:
                # `timeout`'s own code. Behind a generator that draws nothing the
                # exhibit waits on a stream that never comes, which is the same
                # fact as a failed check told differently: the yard has nothing to
                # grade, and so has no verdict that this flight was a world.
                fails.append("the yard's exhibit hung and was stopped (rc 124)")
            else:
                fails.append(f"the yard's exhibit failed (rc {row['exhibit_rc']})")
        if int(row["fleet_down_rc"]) != 0:
            if int(row["ledger"]) >= 2:
                fails.append(f"the yard did not sweep cleanly (rc {row['fleet_down_rc']})")
            else:
                # Rows written before that field could report success recorded 1
                # whether the sweep happened or not, so grading them would
                # accuse a hundred clean flights of a fault the reader invented.
                legacy += 1
        stamp = str(row["stamp"])
        if fails:
            out.append(f"FAIL {stamp} {row['label']}: {'; '.join(fails)}")
    if legacy:
        out.append(
            f"{legacy} row(s) predate the sweep reading and are not graded on it; the sweep is "
            f"graded on every row from now on"
        )

    # 2. Frames, and whether the reading has ever been seen to fail.
    for scenario in sorted({str(r["scenario"]) for r in rows}):
        flown = [r for r in rows if r["scenario"] == scenario]
        zero = [r for r in flown if int(r["frames_dumped"]) == 0]
        nonzero = [r for r in flown if int(r["frames_dumped"]) > 0]
        # What the flights that drew anything staged: the binary the majority drew
        # with. A zero row staged differently was told to do something else, which
        # is the difference between a control and a fault.
        staged = [str(r["renderer_binary"]) for r in nonzero if r["renderer_binary"]]
        ordinary = max(set(staged), key=staged.count) if staged else ""
        for row in zero:
            # Two ways a row is a control by construction: its LABEL names
            # something other than the ordinary build, or the yard staged a
            # DIFFERENT binary for it (recorded in the ledger as it was started).
            # Either way zero frames is what a generator that draws nothing owes.
            binary = str(row["renderer_binary"]) if row["renderer_binary"] else ""
            other = bool(binary) and bool(ordinary) and binary != ordinary
            control = str(row["label"]) != "plain" or other
            staged = f" (staged {binary})" if other else ""
            if control:
                out.append(
                    f"{scenario}: {row['stamp']} {row['label']} kept 0 frames{staged} - the control held, "
                    f"so 'frames arrived' is a reading that can fail"
                )
            else:
                out.append(
                    f"{scenario}: {row['stamp']} {row['label']} kept 0 frames on the ordinary arguments - "
                    f"either nothing rendered or the frame count is not wired; read it as unproven"
                )
        if not zero:
            out.append(
                f"{scenario}: every row kept frames and no control row exists - the frame reading has "
                f"never been seen to fail, so fly one with LABEL=... and an argument that stops drawing"
            )
        if nonzero:
            last = nonzero[-1]
            out.append(
                f"{scenario}: last ordinary flight kept {last['frames_dumped']} frames "
                f"({last['frames_stored']} recorded by the world), sight "
                f"{last['los_deg'] if last['los_deg'] is not None else last['los_note']}"
            )

    # 3. The same thing flown twice: physics must not move.
    groups: dict[tuple, list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault(build_key(row), []).append(row)
    for key, group in sorted(groups.items()):
        if len(group) < 2:
            continue
        scenario, commit, sha, args = key
        # A row with no prefix is not a disagreement: the world printed no series
        # at all (the diagnostic was not armed, or, before orrery's single-craft
        # fix, could not print one). Accusing the generator of moving the world
        # because a row is silent would make this reading cry wolf.
        measured = [r for r in group if r["rate_prefix"]]
        silent = len(group) - len(measured)
        read_prefixes = {str(r["rate_prefix"]) for r in measured}
        if not read_prefixes:
            out.append(
                f"{scenario}: {len(group)} flights of {sha} on {commit} printed no rate series - "
                f"physics unmeasured (is .rate-dump visible to the world?)"
            )
        elif len(read_prefixes) > 1:
            out.append(
                f"{scenario}: {len(measured)} flights of the SAME build {sha} on {commit} disagree on "
                f"the first ticks: {', '.join(sorted(read_prefixes))} - the generator moved the world"
            )
        else:
            ticks = max(int(r["rate_ticks"]) for r in measured)
            flights = f"{len(measured)} flight" + ("" if len(measured) == 1 else "s")
            note = "the same world, drawn twice" if silent == 0 else (
                f"{len(measured)} agree, {silent} printed no series and "
                f"{'is' if silent == 1 else 'are'} not counted"
            )
            out.append(
                f"{scenario}: {flights} of the same build {sha} hash the first {ticks} "
                f"ticks {next(iter(read_prefixes))} - {note}"
            )
        digests = {str(r["digest"]) for r in group if r["digest"]}
        if len(digests) > 1:
            short = sorted(
                m.group(0)[:12] for d in digests if (m := re.search(r"[0-9a-f]{64}", d))
            )
            out.append(
                f"{scenario}: whole-run trajectory digests differ across {len(group)} flights of "
                f"{sha} ({', '.join(short)}) - expected only if the "
                f"flights stopped at different ticks; compare the prefix, not this"
            )
    return out


def main() -> int:
    path = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path("target/acceptance/ledger.jsonl")
    if not path.exists():
        print(f"no ledger at {path} yet - run tests/acceptance/accept_orrery.sh first")
        return 1
    rows = load(path)
    width = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in COLUMNS}
    print("  ".join(c.ljust(width[c]) for c in COLUMNS))
    for row in rows:
        print("  ".join(str(row.get(c, "-")).ljust(width[c]) for c in COLUMNS))
    print()
    for line in verdict(rows):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
