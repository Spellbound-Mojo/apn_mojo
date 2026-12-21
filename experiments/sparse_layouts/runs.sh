#!/usr/bin/env bash
# Run on Linux inside the locked Pixi environment.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=build/sparse_runs
mkdir -p "$out"
source_file=experiments/sparse_layouts/runs.mojo
build() {
    prlimit --as=12000000000:12000000000 --core=0:0 -- mojo build -j4 \
        -O3 --Werror --fp-mode=contract=off -I "$1" "$2" -o "$out/$3"
}
build src "$source_file" current
versions=(current)
if [[ -n "${BASELINE_SRC:-}" ]]; then
    # a4ba94a kept all segments. Count the old buffer in the same place.
    sed -e 's/import _SparseRuns$/import _Segment, _SparseRuns/' \
        -e 's/runs.keys.capacity() \* size_of\[Tuple\[Int, Int\]\]()/runs.segments.capacity() * size_of[_Segment]()/' \
        "$source_file" > "$out/baseline.mojo"
    build "$BASELINE_SRC" "$out/baseline.mojo" baseline
    versions=(baseline current)
fi
for version in "${versions[@]}"; do
    taskset -c "${CPU:-2}" "$out/$version" > "$out/$version.1"
done
for ((i=${#versions[@]}-1; i>=0; i--)); do
    version=${versions[i]}
    taskset -c "${CPU:-2}" "$out/$version" > "$out/$version.2"
done
python3 - "$out" "${versions[@]}" <<'PY'
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys

for version in sys.argv[2:]:
    results = defaultdict(list)
    for n in (1, 2):
        for line in (Path(sys.argv[1]) / f"{version}.{n}").read_text().splitlines():
            kind, *fields = line.split()
            dims = {"lane": 3, "matrix": 1}[kind]
            if int(fields[dims]):  # Skip each warmup.
                results[(kind, *fields[:dims])].append(list(map(int, fields[dims + 1:])))
    assert len(results) == 16
    print(version, "lane: length stored clustered | list bytes | setup tree sequential round-once (us)")
    print(version, "matrix: stored | flat row column (us)")
    for key, rows in results.items():
        assert len(rows) == 14
        scale = [1, 1000, 1000, 1000, 1000] if key[0] == "lane" else [1000] * 3
        print(*key, *(round(median(c) / d, 3) for c, d in zip(zip(*rows), scale, strict=True)))
PY
