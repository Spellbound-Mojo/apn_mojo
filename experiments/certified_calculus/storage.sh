#!/usr/bin/env bash
# Build the allocation probe on Linux x86-64 with Mojo 1.3.
set -euo pipefail
here=$(dirname "$0")
out=${1:-build/storage}
mkdir -p "$out"
g++ -O2 -fPIC -DPROFILE -DPROFILE_MALLOC -c "$here/../sparse_layouts/collect.cpp" -o "$out/profile.o"
pixi run --locked mojo build -j4 -O3 --Werror --fp-mode=contract=off -I src -I "$here" \
    "$here/storage.mojo" -o "$out/probe" -Xlinker "$out/profile.o" -Xlinker -lstdc++ \
    -Xlinker --wrap=KGEN_CompilerRT_AlignedAlloc -Xlinker --wrap=KGEN_CompilerRT_AlignedFree \
    -Xlinker --wrap=malloc -Xlinker --wrap=free
