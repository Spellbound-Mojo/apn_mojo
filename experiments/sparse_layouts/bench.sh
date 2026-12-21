#!/usr/bin/env bash
# Run on Linux inside the repository's locked Pixi environment.
set -euo pipefail
cd "$(dirname "$0")/../.."
tools=experiments/sparse_layouts
out=build/sparse_layouts
mkdir -p "$out"
mojo --version
build() {
    prlimit --as=12000000000:12000000000 --core=0:0 -- mojo build -j4 \
        -O3 --Werror --fp-mode=contract=off -I "$1" "$2" -o "$out/$3"
}
versions=(current)
if [[ -n "${BASELINE_SRC:-}" ]]; then
    # Stage 5 has no views and keeps indices and values on the same record.
    sed -e 's/data.indices().capacity()/data.indices.capacity()/' \
        -e 's/sparse._owner\[\].values.capacity()/data.values.capacity()/' \
        -e '/    print("public"/,/    print("views"/{ /    print("public"/!d; }' \
        -e '/    print("public"/a\
    if len(shape) != 2:\
        return' "$tools/layouts.mojo" > "$out/baseline.mojo"
    build "$BASELINE_SRC" "$out/baseline.mojo" baseline
    versions=(baseline current)
fi
build src "$tools/layouts.mojo" current
for version in "${versions[@]}"; do
    echo "$version"
    taskset -c "${CPU:-4}" "$out/$version" > "$out/$version.txt"
    python3 "$tools/report.py" "$out/$version.txt" | tee "$out/$version.summary"
done
