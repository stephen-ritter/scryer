#!/usr/bin/env bash
# Compile the renderer's GLSL to SPIR-V, committed frozen next to each
# source as `<name>.spv`. `cargo build` never invokes a shader compiler;
# regenerate deliberately whenever a shader changes, and commit both.
#
# Tool: glslc (from shaderc / the Vulkan SDK).
#
# Unlike scripts/gen_proto.sh this has no --check mode: SPIR-V bytes are
# not reproducible across glslc versions, so a byte-level drift gate would
# produce false alarms after any toolchain update.
set -euo pipefail
cd "$(dirname "$0")/../crates/renderer-vk/shaders"

glslc_bin="${GLSLC:-}"
if [[ -z "$glslc_bin" ]]; then
    glslc_bin="$(command -v glslc || true)"
fi
[[ -n "$glslc_bin" && -x "$glslc_bin" ]] || glslc_bin=/usr/local/bin/glslc
if [[ ! -x "$glslc_bin" ]]; then
    echo "error: glslc not found; install shaderc or set GLSLC" >&2
    exit 2
fi

shopt -s nullglob
for src in *.vert *.frag *.comp; do
    "$glslc_bin" --target-env=vulkan1.3 -O "$src" -o "${src}.spv"
    echo "compiled $src -> ${src}.spv"
done
