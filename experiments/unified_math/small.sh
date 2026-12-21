#!/usr/bin/env bash
# Build each spelling from the same path. Use the locked Pixi environment on Linux.
set -euo pipefail
cd "$(dirname "$0")/../.."
tools=experiments/unified_math
out=build/small
mkdir -p "$out"
for variant in original explicit unified; do
    include=src
    cp "$tools/small.mojo" "$out/measure.mojo"
    case "$variant" in
        original)
            include=${BASELINE_SRC:-src}
            # Measure the cost of two individual sparse maps. Keep both results live.
            sed -i 's/sparse_map\[float\.sin_cos\](x)/(sparse_map[float.sin](x), sparse_map[float.cos](x))/' "$out/measure.mojo"
            ;;
        unified)
            sed -i -E 's/batch\.(sin|sin_cos)\(/\1(/g; s/sparse_map\[float\.(sin|sin_cos|exp)\]/\1/g' "$out/measure.mojo"
            ;;
    esac
    echo "Building $variant"
    prlimit --as=12000000000:12000000000 --core=0:0 -- mojo build -j4 -O3 --Werror \
        --fp-mode=contract=off -I "$include" "$out/measure.mojo" -o "$out/$variant"
    size "$out/$variant"
    objcopy -O binary --only-section=.text "$out/$variant" "$out/$variant.text"
    sha256sum "$out/$variant.text"
done
python3 "$tools/small.py" "$out"
