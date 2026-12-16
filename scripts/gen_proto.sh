#!/usr/bin/env bash
# Regenerate the committed crates/viz-wire/src/gen/viz_protobuffer_message.rs.
# `cargo build` does not regenerate it; commit it with any schema change.
#
# Tools:
#   - protoc            https://protobuf.dev/installation/
#   - protoc-gen-prost  cargo install --locked protoc-gen-prost
#
# Modes:
#   scripts/gen_proto.sh          rewrite the frozen file
#   scripts/gen_proto.sh --check  exit 1 if the frozen file is stale
set -euo pipefail
cd "$(dirname "$0")/.."

PROTO_DIR="crates/viz-wire/proto"
PROTO="vizMessage.proto"
GEN_DIR="crates/viz-wire/src/gen"
TARGET="$GEN_DIR/viz_protobuffer_message.rs"

protoc_bin="${PROTOC:-}"
if [[ -z "$protoc_bin" ]]; then
    protoc_bin="$(command -v protoc || true)"
fi
[[ -x "$protoc_bin" ]] || protoc_bin="$HOME/.local/bin/protoc"

plugin_bin="${PROTOC_GEN_PROST:-}"
if [[ -z "$plugin_bin" ]]; then
    plugin_bin="$(command -v protoc-gen-prost || true)"
fi
[[ -x "$plugin_bin" ]] || plugin_bin="$HOME/.cargo/bin/protoc-gen-prost"

if [[ ! -x "$protoc_bin" ]]; then
    echo "error: protoc not found; install it (see header) or set PROTOC" >&2
    exit 2
fi
if [[ ! -x "$plugin_bin" ]]; then
    echo "error: protoc-gen-prost not found; cargo install --locked protoc-gen-prost" >&2
    exit 2
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

"$protoc_bin" \
    --proto_path="$PROTO_DIR" \
    --plugin=protoc-gen-prost="$plugin_bin" \
    --prost_out="$tmp" \
    "$PROTO"

# The plugin writes one file per package.
generated="$tmp/viz_protobuffer_message/vizProtobufferMessage.rs"
if [[ ! -f "$generated" ]]; then
    echo "error: protoc-gen-prost produced no output under $tmp" >&2
    exit 1
fi

if [[ "${1:-}" == "--check" ]]; then
    if cmp -s "$generated" "$TARGET"; then
        echo "frozen protobuf code matches $PROTO_DIR/$PROTO"
    else
        echo "error: $TARGET is stale; run scripts/gen_proto.sh and review the diff" >&2
        exit 1
    fi
else
    mkdir -p "$GEN_DIR"
    cp "$generated" "$TARGET"
    echo "regenerated $TARGET from $PROTO_DIR/$PROTO (review and commit)"
fi
