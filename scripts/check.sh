#!/usr/bin/env bash
# The quality gate for this workspace: formatting, lints, tests, and license
# checks. Everything here must pass before a change is worth reviewing.
set -euo pipefail
cd "$(dirname "$0")/.."

cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

if command -v protoc >/dev/null 2>&1 || [[ -x "$HOME/.local/bin/protoc" ]]; then
    ./scripts/gen_proto.sh --check
else
    echo "note: protoc not installed; frozen protobuf drift check skipped" >&2
fi

if command -v cargo-deny >/dev/null 2>&1; then
    cargo deny check licenses bans sources
else
    echo "note: cargo-deny not installed; license/ban checks skipped" >&2
fi

./scripts/check_provenance.sh

if command -v cargo-about >/dev/null 2>&1; then
    ./scripts/gen_licenses.sh --check
else
    echo "note: cargo-about not installed; third-party license inventory check skipped" >&2
fi
