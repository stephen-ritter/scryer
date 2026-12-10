#!/usr/bin/env python3
"""Print the acceptance ledger: one real scenario, flown per renderer.

Rows come from ``accept_orrery.sh`` (one JSON object per line, under
``target/acceptance/``). The comparison worth reading is down a column: the
same scenario under two renderers must agree that the yard flew and that the
yard's own verdict passed, must report a gap of the same order, and must leave
the world's physics where it found it.

    python3 tests/acceptance/read_ledger.py [ledger.jsonl]
"""

from __future__ import annotations

import json
import pathlib
import sys

COLUMNS = (
    "stamp",
    "leg",
    "label",
    "scenario",
    "fleet_up_rc",
    "exhibit_rc",
    "frames_dumped",
    "los_deg",
    "rate_prefix",
)


def load(path: pathlib.Path) -> list[dict[str, object]]:
    """Rows as written, with every field the reader leans on defaulted.

    The ledger is append-only history: rows written before a field existed are
    still evidence, so a missing key reads as "not measured" and never as a
    crash or a zero.
    """
    rows = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    for row in rows:
        row.setdefault("los_deg", None)
        row.setdefault("los_note", "field not recorded for this row")
        row.setdefault("rate_prefix", None)
        row.setdefault("rate_ticks", 0)
        row.setdefault("frames_dumped", 0)
    return rows


def verdict(rows: list[dict[str, object]]) -> list[str]:
    """Cross-leg readings for one scenario: what must be equal, and is it."""
    out = []
    for scenario in sorted({str(r["scenario"]) for r in rows}):
        legged: dict[str, dict[str, object]] = {}
        attempts: dict[str, int] = {}
        for row in rows:
            if row["scenario"] != scenario:
                continue
            attempts[str(row["leg"])] = attempts.get(str(row["leg"]), 0) + 1
            legged[str(row["leg"])] = row  # the last attempt is the one on the record
        for leg, count in sorted(attempts.items()):
            if count > 1:
                out.append(f"{scenario}: {count} {leg} attempts flown; the last one is compared")
        if len(legged) < 2:
            out.append(f"{scenario}: only {sorted(legged)} flown; no cross-leg reading yet")
            continue
        viz, scry = legged["vizard"], legged["scryer"]
        for key, label in (
            ("fleet_up_rc", "the yard booted"),
            ("exhibit_rc", "the yard's exhibit run"),
        ):
            both_ok = viz[key] == 0 and scry[key] == 0
            state = "agrees, and passes" if both_ok else f"differs or failed ({viz[key]} vs {scry[key]})"
            out.append(f"{scenario}: {label} {state}")
        if viz["los_deg"] is None or scry["los_deg"] is None:
            out.append(
                f"{scenario}: no LOS gap on both legs "
                f"(vizard {viz.get('los_note')!r}, scryer {scry.get('los_note')!r}) - sight is unmeasured here"
            )
        else:
            ratio = scry["los_deg"] / viz["los_deg"] if viz["los_deg"] else float("inf")
            out.append(
                f"{scenario}: LOS gap from pixels - vizard {viz['los_deg']} deg, "
                f"scryer {scry['los_deg']} deg ({ratio:.2f}x), bound 1.01x the declared FOV"
            )
        if viz["rate_prefix"] is None or scry["rate_prefix"] is None:
            out.append(
                f"{scenario}: physics not compared - the world printed no "
                f"RATESERIES prefix (rate-dump armed? vizard {viz.get('rate_prefix')!r}, "
                f"scryer {scry.get('rate_prefix')!r})"
            )
        elif viz["rate_prefix"] == scry["rate_prefix"]:
            out.append(
                f"{scenario}: first {scry['rate_ticks']} ticks of (sim time, |omega|) hash "
                f"{scry['rate_prefix']} on both - the renderer moved no physics"
            )
        else:
            out.append(
                f"{scenario}: physics MOVED ({viz['rate_prefix']} -> {scry['rate_prefix']}) over the "
                f"first {scry['rate_ticks']} ticks - a renderer changed the world it was to draw"
            )
        if int(scry["frames_dumped"]) == 0:
            out.append(f"{scenario}: scryer leg dumped no frames - nothing was rendered, so read the verdict twice")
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
