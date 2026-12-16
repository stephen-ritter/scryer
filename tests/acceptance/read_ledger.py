#!/usr/bin/env python3
"""Summarize the acceptance log written by `accept_orrery.sh`.

Per run: orrery's start, check and stop exit codes; frames kept; and a hash of
the first ticks of each vehicle's (sim time, |omega|) series, which must match
across repeats of the same build. A control run that draws nothing must show
zero frames.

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

# Missing keys in older rows read as "not recorded".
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
    """Every row in the log, with ``DEFAULTS`` filled in."""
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
    """Identify a run by scenario, orrery commit, binary and arguments.

    The `--dump-images` path is dropped because it is unique per run.
    """
    sha = str(row["renderer_sha256"][0][:12]) if row["renderer_sha256"] else "unknown"
    args = re.sub(r"--dump-images\s+\S+", "", str(row["renderer_args"])).strip()
    return (str(row["scenario"]), str(row["orrery_commit"]), sha, args)


def verdict(rows: list[dict[str, object]]) -> list[str]:
    """Report lines for the logged runs."""
    out = []

    # 1. Per-row exit codes.
    legacy = 0
    for row in rows:
        fails = []
        if row["fleet_up_rc"] != 0:
            fails.append(f"orrery refused to start (rc {row['fleet_up_rc']})")
        if row["exhibit_rc"] != 0:
            if int(row["exhibit_rc"]) == 124:
                # 124 is timeout(1)'s exit code.
                fails.append("orrery's checks hung and were stopped (rc 124)")
            else:
                fails.append(f"orrery's checks failed (rc {row['exhibit_rc']})")
        if int(row["fleet_down_rc"]) != 0:
            if int(row["ledger"]) >= 2:
                fails.append(f"orrery did not stop cleanly (rc {row['fleet_down_rc']})")
            else:
                # Format-1 rows recorded this code unreliably.
                legacy += 1
        stamp = str(row["stamp"])
        if fails:
            out.append(f"FAIL {stamp} {row['label']}: {'; '.join(fails)}")
    if legacy:
        out.append(
            f"{legacy} row(s) predate the stop reading and are not graded on it; every "
            f"row from now on is"
        )

    # 2. Frame counts, including control runs.
    for scenario in sorted({str(r["scenario"]) for r in rows}):
        flown = [r for r in rows if r["scenario"] == scenario]
        zero = [r for r in flown if int(r["frames_dumped"]) == 0]
        nonzero = [r for r in flown if int(r["frames_dumped"]) > 0]
        # A zero-frame row with a different binary than most is a control run.
        staged = [str(r["renderer_binary"]) for r in nonzero if r["renderer_binary"]]
        ordinary = max(set(staged), key=staged.count) if staged else ""
        for row in zero:
            binary = str(row["renderer_binary"]) if row["renderer_binary"] else ""
            other = bool(binary) and bool(ordinary) and binary != ordinary
            control = str(row["label"]) != "plain" or other
            note = f" (staged {binary})" if other else ""
            if control:
                out.append(
                    f"{scenario}: {row['stamp']} {row['label']} kept 0 frames{note} - the control held, "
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
                f"never been seen to fail, so run one with LABEL=... and an argument that stops drawing"
            )
        if nonzero:
            last = nonzero[-1]
            out.append(
                f"{scenario}: last ordinary run kept {last['frames_dumped']} frames "
                f"({last['frames_stored']} recorded by the world), sight "
                f"{last['los_deg'] if last['los_deg'] is not None else last['los_note']}"
            )

    # 3. Repeated runs of one build must agree on the physics.
    groups: dict[tuple, list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault(build_key(row), []).append(row)
    for key, group in sorted(groups.items()):
        if len(group) < 2:
            continue
        scenario, commit, sha, args = key
        # Rows without a prefix printed no series and are not compared.
        measured = [r for r in group if r["rate_prefix"]]
        silent = len(group) - len(measured)
        read_prefixes = {str(r["rate_prefix"]) for r in measured}
        if not read_prefixes:
            out.append(
                f"{scenario}: {len(group)} runs of {sha} on {commit} printed no rate series - "
                f"physics unrecorded (is .rate-dump visible to the world?)"
            )
        elif len(read_prefixes) > 1:
            out.append(
                f"{scenario}: {len(measured)} runs of the SAME build {sha} on {commit} disagree on "
                f"the first ticks: {', '.join(sorted(read_prefixes))} - the generator moved the world"
            )
        else:
            ticks = max(int(r["rate_ticks"]) for r in measured)
            runs = f"{len(measured)} run" + ("" if len(measured) == 1 else "s")
            note = "the same world, drawn twice" if silent == 0 else (
                f"{len(measured)} agree, {silent} printed no series and "
                f"{'is' if silent == 1 else 'are'} not counted"
            )
            out.append(
                f"{scenario}: {runs} of the same build {sha} hash the first {ticks} "
                f"ticks {next(iter(read_prefixes))} - {note}"
            )
        digests = {str(r["digest"]) for r in group if r["digest"]}
        if len(digests) > 1:
            short = sorted(
                m.group(0)[:12] for d in digests if (m := re.search(r"[0-9a-f]{64}", d))
            )
            out.append(
                f"{scenario}: whole-run trajectory digests differ across {len(group)} runs of "
                f"{sha} ({', '.join(short)}) - expected only if the "
                f"runs stopped at different ticks; compare the prefix, not this"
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
