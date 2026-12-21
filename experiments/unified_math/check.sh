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
    python3 "$tools/test_catalog.py"
    # Compile these independently. One failed specialization can otherwise
    # prevent all later calls in the same file from being checked.
    sparse_reject() {
        cat > "$out/reject.mojo" <<MOJO
from apn_mojo import (
    ArithmeticContext, BallContext, Batch, Complex, Float, SparseBatch,
    add, batch, erf, hyp2f1, sin, sin_cos,
)


def main() raises:
    var x = SparseBatch[${3:-Float}](shape=[2], fill=${3:-Float}(0))
    $1
MOJO
        reject "$2"
        if grep -E "Float expects Integer|cannot unpack value|is not subscriptable|ambiguous call" "$out/reject.log"; then
            exit 1
        fi
    }
    addition="add takes one SparseBatch with scalar operands."
    sparse_reject '_ = sin_cos(x, context=BallContext())' "error: no matching function in call to 'sin_cos'"
    sparse_reject '_ = batch.sin_cos(x)[0]' "This function takes Integer, Rational, Float or Ball elements." Complex
    sparse_reject '_ = add(x, x)' "$addition"
    sparse_reject '_ = add(x, x, context=ArithmeticContext())[0]' "$addition"
    sparse_reject '_ = batch.add(x, Batch[Float](Float(2)))' "$addition"
    sparse_reject '_ = hyp2f1(1, x, 3, x)' "hyp2f1 takes one SparseBatch with scalar operands."
    sparse_reject '_ = batch.hyp2f1(x, 2, x, 4, context=ArithmeticContext())' "hyp2f1 takes one SparseBatch with scalar operands."
    sparse_reject '_ = sin(x, context=BallContext())' "error: no matching function in call to 'sin'"
    sparse_reject '_ = erf(x)' "This function takes Integer, Rational, Float or Ball elements." Complex
    cat > "$out/sparse.mojo" <<'MOJO'
import test_sparse_unified
import test_sparse_masks
import test_sparse_operands


def main() raises:
    test_sparse_unified.main()
    test_sparse_masks.main()
    test_sparse_operands.main()
MOJO
    "${compile[@]}" -O3 -I "$tools" "$out/sparse.mojo" -o "$out/sparse"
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
