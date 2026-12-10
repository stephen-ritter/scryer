#!/usr/bin/env bash
# Provenance gate: what ships, where it came from, and who has to be named.
# Part of scripts/check.sh; needs only git, awk, sed and coreutils.
set -euo pipefail
cd "$(dirname "$0")/.."

MANIFEST=assets/MANIFEST
ATTRIBUTION=LICENSES/ATTRIBUTION.txt
fail=0
note() { echo "provenance: $*" >&2; fail=1; }

# Source hosts we take shipped assets from, and licences that permit
# redistribution. Anything new has to be added here deliberately.
HOSTS="www.solarsystemscope.com"
LICENSES="CC-BY-4.0 CC0-1.0 CDLA-Permissive-2.0 ISC MIT Apache-2.0 OFL-1.1 BSD-3-Clause Zlib"

# Every file in assets/ is declared, and every declaration has a file.
for path in assets/*; do
    file=${path##*/}
    [[ "$file" == "MANIFEST" ]] && continue
    awk -F'\t' -v f="$file" '!/^#/ && $2 == f { found = 1 } END { exit !found }' "$MANIFEST" \
        || note "$file has no row in $MANIFEST"
done
while IFS=$'\t' read -r name file _rest; do
    [[ -z "$name" || "$name" == \#* ]] && continue
    [[ -f "assets/$file" ]] || note "$name: manifest lists $file, which is absent"
done <"$MANIFEST"

# Each row carries a hash, a redistributable licence and an https source.
while IFS=$'\t' read -r name _file hash licence attribution url _rest; do
    [[ -z "$name" || "$name" == \#* ]] && continue
    [[ -n "$hash" && -n "$licence" && -n "$attribution" && "$url" == https://* ]] \
        || note "$name: row lacks sha256, licence, attribution or an https url"
    host=$(printf '%s' "$url" | cut -d/ -f3)
    [[ " $HOSTS " == *" $host "* ]] || note "$name: source host '$host' is not approved"
    [[ " $LICENSES " == *" $licence "* ]] \
        || note "$name: licence '$licence' does not permit shipping the file"
done <"$MANIFEST"

# Every licensor the manifest names is credited, in the same commit.
while IFS=$'\t' read -r name _file _hash _licence attribution _rest; do
    [[ -z "$name" || "$name" == \#* ]] && continue
    licensor=${attribution%% (*}
    grep -qF "$licensor" "$ATTRIBUTION" \
        || note "$name: licensor '$licensor' is absent from $ATTRIBUTION"
done <"$MANIFEST"

# The manifest says when the licence was read and where the record is.
grant=$(sed -n 's/^# Grant: //p' "$MANIFEST" | head -1)
[[ -n "$grant" ]] || note "$MANIFEST lacks the '# Grant:' line naming the licence, date and url"
evidence=$(sed -n 's/^# Evidence: //p' "$MANIFEST" | head -1)
[[ -n "$evidence" && -f "$evidence" ]] || note "$MANIFEST cites '$evidence', which is absent"

# No third-party asset containers or shader sources are tracked.
foreign=$(git ls-files | grep -Ei '\.(assets|bundle|shader|cginc|hlsl|cgfx|tga|psd|dds)$' || true)
[[ -z "$foreign" ]] || note "tracked files in another engine's asset formats: $(tr '\n' ' ' <<<"$foreign")"

# Product code never reaches for an install of the reference renderer.
reache=$(grep -rniE '\.vizard|Vizard_Linux|Vizard\.x86_64' crates --include='*.rs' || true)
[[ -z "$reache" ]] || note "crates/ references a Vizard install: $reache"

if (( fail )); then
    echo "provenance FAILED" >&2
    exit 1
fi
echo "provenance ok: $(grep -cv '^#' "$MANIFEST") assets, $(cut -f5 <<<"$(grep -v '^#' "$MANIFEST")" | sort -u | wc -l) licensors, all credited"
