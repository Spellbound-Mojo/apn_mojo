#!/usr/bin/env bash
# Run on Linux inside the repository's locked Pixi environment.
set -euo pipefail
cd "$(dirname "$0")/../.."
python3 scripts/math_api/generate.py --check
python3 scripts/math_api/test_catalog.py
python3 scripts/math_api/root_tests.py
out=build/unified
compile=(prlimit --as=12000000000:12000000000 --core=0:0 -- mojo build -j4 --Werror --fp-mode=contract=off -I src -I tests)

# The scalar operand names now apply to dense and sparse batches as well.
cat > "$out/reject.mojo" <<'MOJO'
from apn_mojo import Batch, Float, Integer, sin, reciprocal, add

def main() raises:
    var x = Batch[Float](Float(1))
    print(sin(values=x))
    print(reciprocal(values=x))
    print(add(a=Batch[Integer](Integer(1)), b=Integer(1)))
MOJO
reject() {
    if "${compile[@]}" -O0 "$out/reject.mojo" -o "$out/reject" > "$out/reject.log" 2>&1; then
        echo "Invalid program unexpectedly accepted" >&2
        exit 1
    fi
    for diagnostic in "$@"; do
        grep -F "$diagnostic" "$out/reject.log" || { cat "$out/reject.log" >&2; exit 1; }
    done
}
reject "error: no matching function in call to 'sin'" \
       "error: no matching function in call to 'reciprocal'" \
       "error: no matching function in call to 'add'"

# The reader must carry the interior origin across the accessor call.
# Compile each invalid use independently and never run the program.
cat > "$out/reject.mojo" <<'MOJO'
from apn_mojo.batch._values import _Values

def main():
    var owner = _Values[Int]([7, 8, 9])
    ref prior = owner[0]
    owner.list.append(12)
    print(prior)
MOJO
reject 'error: use of invalidated interior reference' 'owner.list["element"]'

cat > "$out/reject.mojo" <<'MOJO'
from apn_mojo import Float
from apn_mojo.float._batch_storage import _FloatInput
from apn_mojo.batch._slices import _Selection

def main() raises:
    var data = _FloatInput(Float(1), _Selection(0, 1, 1))
    ref prior = data.element(0)
    data.scalar = Float(2)
    print(prior)
MOJO
reject 'error: use of invalidated interior reference' 'data.scalar["value"]'

# Finishing an Integer consumes its word buffer and ends the pointer loan.
cat > "$out/reject.mojo" <<'MOJO'
from apn_mojo.integer.value import _ResultWords

def main() raises:
    var words = _ResultWords(5)
    var target = words.ptr()
    var result = words^.finish(False)
    print(result, target[])
MOJO
reject "error: use of uninitialized value 'words'" 'print(result, target[])'

# The quotient and remainder must each borrow the division workspace.
for digit in q r; do
    cat > "$out/reject.mojo" <<MOJO
from std.builtin.builtin_slice import ContiguousSlice
from apn_mojo.integer._limbs import _divide_normalized

def main():
    var storage: List[UInt64] = [17, 5, 0, 0, 0, 0]
    var q, r, _ = _divide_normalized(
        Span(storage), 2, ContiguousSlice(0, 1, None), ContiguousSlice(1, 2, None),
    )
    storage.append(0)
    print(${digit}[0])
MOJO
    reject 'error: use of invalidated interior reference' 'storage["element"]'
done

# Neither the base nor the result may share storage with the spare buffer.
for alias in base output; do
    cat > "$out/reject.mojo" <<MOJO
from apn_mojo.integer._limbs import _power_limbs

def main() raises:
    var base: List[UInt64] = [3, 1]
    var output = List[UInt64](length=10, fill=0)
    _ = _power_limbs(Span(base), 5, Span(output), Span(${alias}))
MOJO
    reject 'error: aliasing values passed' "argument in '_power_limbs' call"
done

# A sine view must borrow the actual buffer, even after unwrapping it.
cat > "$out/reject.mojo" <<'MOJO'
from apn_mojo import Float
from apn_mojo.ball._medium import _TrigBuffers, _sin_cos_fixed

def escape(owner: _TrigBuffers) raises -> ImmSpan[
    UInt64, origin_of(owner.sin_a, owner.sin_b, owner.cos_a, owner.cos_b)
]:
    var buffers = _TrigBuffers()
    var result = _sin_cos_fixed(Float(1), 61, 1, buffers)
    return result.value().sine

def main() raises:
    var owner = _TrigBuffers()
    print(escape(owner)[0])
MOJO
reject 'error:' 'return result.value().sine' 'buffers.sin_a' 'owner.sin_a'

# The quotient becomes the square, so it must have its own storage.
cat > "$out/reject.mojo" <<'MOJO'
from apn_mojo.integer._square_root import _dc_sqrt_rem

def main() raises:
    var digits = List[UInt64](length=6, fill=UInt64.max)
    var root = List[UInt64](length=3, fill=0)
    _ = _dc_sqrt_rem(Span(root), Span(digits), Span(root))
MOJO
reject 'error: aliasing values passed' "argument in '_dc_sqrt_rem' call"

# Multiplying in place has its own single-span kernel.
cat > "$out/reject.mojo" <<'MOJO'
from apn_mojo.integer._limbs import _multiply_limb_into

def main():
    var words: List[UInt64] = [3, 1]
    _ = _multiply_limb_into(Span(words), Span(words), 7)
MOJO
reject 'error: aliasing values passed' "argument in '_multiply_limb_into' call"

# The entry point checks disjoint storage before lending the workspace.
cat > "$out/reject.mojo" <<'MOJO'
from apn_mojo.integer._multiplication import _multiply_into

def main():
    var x = List[UInt32](length=96, fill=1)
    var output = List[UInt32](length=193, fill=0)
    _ = _multiply_into(Span(x), Span(x), Span(output)[:192], True, Span(output))
MOJO
reject 'error: aliasing values passed' "argument in '_multiply_into' call"

cat > "$out/reject.mojo" <<'MOJO'
from apn_mojo.integer._multiplication import _multiply_into

def main():
    var x = List[UInt32](length=192, fill=1)
    _ = _multiply_into(Span(x)[:96], Span(x)[:96], Span(x), True)
MOJO
reject 'error: aliasing values passed' "argument in '_multiply_into' call"

# Even inside recursion, the product cannot overwrite a live operand.
cat > "$out/reject.mojo" <<'MOJO'
from apn_mojo.integer._multiplication import _product_recursive

def main():
    var x = List[UInt32](length=192, fill=1)
    _product_recursive(
        Span(x)[:96], Span(x)[:96], Span(x), Span[UInt32, MutAnyOrigin](), True,
    )
MOJO
reject 'error: aliasing values passed' "argument in '_product_recursive' call"

# A word view of the product still borrows the original limb storage.
cat > "$out/reject.mojo" <<'MOJO'
from apn_mojo.integer._limbs import _product_words

def consume(words: ImmSpan[UInt32, _], limbs: MutSpan[UInt64, _]):
    limbs[0] = UInt64(words[0])

def main():
    var x = List[UInt64](length=2, fill=1)
    consume(_product_words(Span(x)), Span(x))
MOJO
reject 'error: aliasing values passed' "argument in 'consume' call"

# Replacing an Integer invalidates a borrowed view of its magnitude.
cat > "$out/reject.mojo" <<'MOJO'
from apn_mojo import Integer

def main() raises:
    var x = Integer(1) << 120
    var small = x._inline_words()
    var words = x._words_span(small)
    x += 1
    print(words[0])
MOJO
reject 'error: use of invalidated interior reference' 'origin was invalidated here'

# An in-place shift must use the single-buffer overload.
cat > "$out/reject.mojo" <<'MOJO'
from apn_mojo.integer._limbs import _shift_right_limbs

def main():
    var words: List[UInt64] = [3, 1]
    _shift_right_limbs(Span(words), 1, Span(words))
MOJO
reject 'error: aliasing values passed' "argument in '_shift_right_limbs' call"

# Replacing the limb buffer's heap invalidates the first view.
cat > "$out/reject.mojo" <<'MOJO'
from apn_mojo.integer._limbs import _LimbBuffer

def main():
    var space = _LimbBuffer[4]()
    var first = space.allocate(12)
    first[0] = 1
    var second = space.allocate(24)
    second[0] = 2
    print(first[0], second[0])
MOJO
reject 'error: use of invalidated interior reference' 'space.heap["element"]'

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
addition="add cannot mix SparseBatch and Batch operands."
sparse_reject '_ = sin_cos(x, context=BallContext())' "error: no matching function in call to 'sin_cos'"
sparse_reject '_ = batch.sin_cos(x)[0]' "This function takes Integer, Rational, Float or Ball elements." Complex
sparse_reject '_ = add(x, Batch[Float](Float(1)))' "$addition"
sparse_reject '_ = add(Batch[Float](Float(2)), x, context=ArithmeticContext())[0]' "$addition"
sparse_reject '_ = batch.add(x, Batch[Float](Float(2)))' "$addition"
sparse_reject '_ = hyp2f1(1, x, 3, Batch[Float](Float(1)))' "hyp2f1 cannot mix SparseBatch and Batch operands."
sparse_reject '_ = batch.hyp2f1(x, Batch[Float](Float(2)), x, 4, context=ArithmeticContext())' "hyp2f1 cannot mix SparseBatch and Batch operands."
sparse_reject '_ = sin(x, context=BallContext())' "error: no matching function in call to 'sin'"
sparse_reject '_ = erf(x)' "This function takes Integer, Rational, Float or Ball elements." Complex

sparse_reject '_ = batch.prod(x)' "Exact reductions require Integer or Rational elements."
sparse_reject '_ = batch.argmax(x)' "argmax and argmin take Integer, Rational or Float batches" Complex
sparse_reject '_ = batch.max(x)' "max and min take Integer, Rational, Float or Ball batches" Complex

if [[ "${1:-}" == --diagnostics-only ]]; then exit 0; fi
cat > "$out/check.mojo" <<'MOJO'
import test_unified
import test_sparse_unified
import test_sparse_operands
import test_sparse_alignment
import test_sparse_masks
import test_sparse_reductions
import test_sparse_views
import test_sparse_contracts
import test_root_cases
import test_root_batch_functions
import test_root_batch_math
import test_root_batch_promotions


def main() raises:
    test_unified.main()
    test_sparse_unified.main()
    test_sparse_operands.main()
    test_sparse_alignment.main()
    test_sparse_masks.main()
    test_sparse_reductions.main()
    test_sparse_views.main()
    test_sparse_contracts.main()
    test_root_cases.main()
    test_root_batch_functions.main()
    test_root_batch_math.main()
    test_root_batch_promotions.main()
MOJO
"${compile[@]}" -O3 "$out/check.mojo" -o "$out/check"
"$out/check"
