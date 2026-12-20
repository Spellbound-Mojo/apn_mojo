#!/usr/bin/env bash
# Run in the locked Pixi environment on High-RAM Linux Colab.
set -euo pipefail
cd "$(dirname "$0")/../.."
tools=experiments/unified_math
bash "$tools/stage.sh" --sparse
out=build/pairs
mkdir -p "$out"
build() {
    local driver=$1
    shift
    prlimit --as=12000000000:12000000000 --core=0:0 -- mojo build -j2 --Werror \
        --fp-mode=contract=off -I build/unified -I "$tools" "$tools/$driver.mojo" -o "$out/$1" "${@:2}"
}
case "${1:-}" in
    --check-kernel)
        build check_pair_kernel check_kernel -O3
        "$out/check_kernel"
        ;;
    --asan)
        build profile_pairs check -O1 --sanitize=address
        "$out/check" check
        ;;
    "")
        build profile_pairs profile -O3
        python3 "$tools/profile_pairs.py" "$out/profile"
        ;;
    *) echo "usage: $0 [--asan|--check-kernel]" >&2; exit 2 ;;
esac
