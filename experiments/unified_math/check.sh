#!/usr/bin/env bash
# Run on Linux Colab inside the repository's locked Pixi environment.
set -euo pipefail
cd "$(dirname "$0")/../.."
tools=experiments/unified_math
python3 "$tools/stage.py"
case "${1:-}" in
    --decoupled) python3 "$tools/decouple.py" ;;
    "") ;;
    *) echo "usage: $0 [--decoupled]" >&2; exit 2 ;;
esac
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
if "${compile[@]}" -O0 "$out/reject.mojo" -o "$out/reject" > "$out/reject.log" 2>&1; then
    echo "Scalar inputs unexpectedly accepted by the batch overloads" >&2
    exit 1
fi
for name in sin reciprocal add; do
    grep -F "error: no matching function in call to '$name'" "$out/reject.log"
done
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
