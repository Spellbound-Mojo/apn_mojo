#!/usr/bin/env bash
# Linux x86-64, from the project root. First argument is the source root.
set -euo pipefail
src=${1:-src}
out=${2:-build/collection}
mkdir -p "$out"
here=$(dirname "$0")
for mode in memory time; do
    cflags=()
    ldflags=()
    if [[ $mode == memory ]]; then
        cflags=(-DPROFILE)
        ldflags=(-Xlinker --wrap=KGEN_CompilerRT_AlignedAlloc -Xlinker --wrap=KGEN_CompilerRT_AlignedFree)
    fi
    g++ -O2 -fPIC "${cflags[@]}" -c "$here/collect.cpp" -o "$out/$mode.o"
    pixi run --locked mojo build -j4 -O3 --Werror --fp-mode=contract=off -I "$src" \
        "$here/collect.mojo" -o "$out/$mode" -Xlinker "$out/$mode.o" -Xlinker -lstdc++ "${ldflags[@]}"
done
"$out/memory" 1 2 > "$out/bytes"
awk '$4 <= 0 || $5 <= 0 || $5 > $4 {exit 1} END {if (NR != 48) exit 1}' "$out/bytes"
"$out/memory" 1 2 prefix > "$out/prefix"
awk '$4 <= 0 || $5 <= 0 || $5 > $4 {exit 1} END {if (NR != 24) exit 1}' "$out/prefix"
