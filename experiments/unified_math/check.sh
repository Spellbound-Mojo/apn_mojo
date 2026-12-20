#!/usr/bin/env bash
# Run on Linux Colab inside the repository's locked Pixi environment.
set -euo pipefail
cd "$(dirname "$0")/../.."
tools=experiments/unified_math
bash "$tools/stage.sh" "$@"
out=build/unified
compile=(prlimit --as=12000000000:12000000000 --core=0:0 -- mojo build -j4 --Werror --fp-mode=contract=off -I "$out")

# Batch-only keyword names force resolution against the new overloads. An
# implicit rank-zero conversion must never make those overloads viable.
cat > "$out/reject.mojo" <<'MOJO'
from apn_mojo import Float, Integer, sin, reciprocal, add

def main() raises:
    var x = Float(1)
    print(sin(values=x))
    print(reciprocal(values=x))
    print(add(a=Integer(1), b=Integer(1)))
MOJO
reject() {
    if "${compile[@]}" -O0 "$out/reject.mojo" -o "$out/reject" > "$out/reject.log" 2>&1; then
        echo "Unsupported inputs unexpectedly accepted" >&2
        exit 1
    fi
    for diagnostic in "$@"; do
        grep -F "$diagnostic" "$out/reject.log" || { cat "$out/reject.log" >&2; exit 1; }
    done
}
reject "error: no matching function in call to 'sin'" \
       "error: no matching function in call to 'reciprocal'" \
       "error: no matching function in call to 'add'"

if [[ "${1:-}" == --sparse ]]; then
    sparse_reject() {
        cat > "$out/reject.mojo" <<MOJO
from apn_mojo import SparseBatch, Float, Complex, sin_cos, add, sin, erf, BallContext

def main() raises:
    var x = SparseBatch[${3:-Float}](shape=[2], fill=${3:-Float}(0))
    _ = $1
MOJO
        reject "$2"
    }
    # With no sparse overload the scalar adapter rejects the attempted
    # conversion during specialization. Check these calls independently.
    scalar_input="constraint failed: Float expects Integer, Rational, or a supported native numeric value"
    sparse_reject 'sin_cos(x)' "$scalar_input"
    sparse_reject 'add(x, x)' "$scalar_input"
    sparse_reject 'sin(x, context=BallContext())' "error: no matching function in call to 'sin'"
    sparse_reject 'erf(x)' \
        "This function takes Integer, Rational, Float or Ball elements." Complex
    "${compile[@]}" -O3 "$tools/test_sparse_unified.mojo" -o "$out/sparse"
    "$out/sparse"
fi
cat > "$out/check.mojo" <<'MOJO'
import test_unified
import test_root_batch_functions
import test_root_batch_math
import test_root_batch_promotions


def main() raises:
    test_unified.main()
    test_root_batch_functions.main()
    test_root_batch_math.main()
    test_root_batch_promotions.main()
MOJO
"${compile[@]}" -O3 -I "$tools" -I tests "$out/check.mojo" -o "$out/check"
"$out/check"
