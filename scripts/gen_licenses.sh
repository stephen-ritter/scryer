#!/usr/bin/env bash
# Regenerate LICENSES/RUST-THIRD-PARTY.txt from Cargo.lock with cargo-about.
# With --check, fail (with a diff hint) if the committed file has drifted.
set -euo pipefail
cd "$(dirname "$0")/.."

out="LICENSES/RUST-THIRD-PARTY.txt"
tmp="$(mktemp)"
# Config is picked up as ./about.toml; the positional argument is the template.
cargo about generate about.hbs >"$tmp"

if [ "${1:-}" = "--check" ]; then
    if [ ! -f "$out" ]; then
        echo "error: $out is missing; run scripts/gen_licenses.sh" >&2
        exit 1
    fi
    if ! cmp -s "$tmp" "$out"; then
        echo "error: $out is stale; run scripts/gen_licenses.sh and commit the result" >&2
        diff -u "$out" "$tmp" | head -40 || true
        exit 1
    fi
else
    mkdir -p LICENSES
    mv "$tmp" "$out"
    echo "wrote $out"
fi
