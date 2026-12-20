#!/usr/bin/env bash
# Run on an otherwise idle Linux Colab VM inside the locked Pixi environment.
set -euo pipefail
cd "$(dirname "$0")/../.."
tools=experiments/unified_math
bash "$tools/stage.sh" "$@"
mojo --version
for version in A B B A A B; do
    source_dir=src
    cp "$tools/timing.mojo" build/bench.mojo
    if [[ "$version" == B ]]; then
        source_dir=build/unified
        sed -i 's/from apn_mojo import batch as ops/import apn_mojo as ops/' build/bench.mojo
        if [[ "${1:-}" == --sparse ]]; then
            sed -i 's/sparse_map\[float.sin\]/ops.sin/g; s/sparse_map\[float.exp\]/ops.exp/g' build/bench.mojo
        fi
    fi
    echo "Build $version"
    time prlimit --as=12000000000:12000000000 --core=0:0 -- mojo build -j4 -O3 --Werror \
        --fp-mode=contract=off -I "$source_dir" build/bench.mojo -o "build/$version"
    size "build/$version"
    wc -c "build/$version"
done
python3 "$tools/compare.py" build/A build/B
