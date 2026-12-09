#!/usr/bin/env bash
# Run the live Basilisk conformance probe: start scryer, drive it with a
# real Basilisk vizInterface world, tear down. Point BSK_PYTHON at a Python
# environment with Basilisk installed (the wheel, any recent line).
set -euo pipefail
cd "$(dirname "$0")/../.."

BSK_PYTHON="${BSK_PYTHON:-python3}"
if ! "$BSK_PYTHON" -c "import Basilisk" >/dev/null 2>&1; then
    echo "error: BSK_PYTHON ($BSK_PYTHON) has no Basilisk; export BSK_PYTHON=/path/to/venv/bin/python" >&2
    exit 2
fi

cargo build -q --release -p scryer

port=$(( (RANDOM % 2000) + 20000 ))
./target/release/scryer --bind "tcp://127.0.0.1:${port}" &
scryer_pid=$!
trap 'kill $scryer_pid 2>/dev/null || true' EXIT
sleep 1

SCRYER_PORT="$port" "$BSK_PYTHON" tests/live_basilisk/world_probe.py
