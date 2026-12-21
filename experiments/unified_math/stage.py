"""Stage a temporary Option B package and root-spelling tests without editing src/ or tests/.

All mapped operands and controls are declared in catalog.py.
"""
import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

from catalog import unary_contracts, additional_contracts
import unary
import declarations
import operands
import scalars

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "build/unified"
PKG = OUT / "apn_mojo"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sparse", action="store_true")
    args = parser.parse_args()
    # Remove modules from prior trials. Restore the staging area
    # without discarding any unrelated file in the user's build tree.
    (PKG / "common/_adapters.mojo").unlink(missing_ok=True)
    (PKG / "batch/sparse_mask.mojo").unlink(missing_ok=True)
    shutil.copytree(ROOT / "src/apn_mojo", PKG, dirs_exist_ok=True)
    scalar = PKG / "common/functions.mojo"
    catalog = unary_contracts() if args.sparse else {}
    exports = json.loads((ROOT / "docs/public-exports.json").read_text())["exports"]
    overloads, names = declarations.additions(exports, args.sparse)
    # Verify the clean copy before applying the reviewed storage patch.
    original = ROOT / "src/apn_mojo"
    paths = {p.relative_to(original) for p in original.rglob("*.mojo")}
    if paths != {p.relative_to(PKG) for p in PKG.rglob("*.mojo")}:
        raise ValueError("Unexpected module in the staged package")
    for path in paths:
        if (PKG / path).read_bytes() != (original / path).read_bytes():
            raise ValueError(f"Unexpected source change in {path}")
    if args.sparse:
        checked = (Path(__file__).parent / "test_sparse_unified.mojo").read_text()
        cases = set(re.findall(r"_(?:check|pair)\(math\.(\w+)\(", checked))
        if not cases or cases != catalog.keys():
            raise ValueError(f"Review sparse test coverage for {sorted(cases ^ catalog.keys())}")
        tested = (Path(__file__).parent / "test_sparse_operands.mojo").read_text()
        missing = {op.name for op in additional_contracts()} - set(re.findall(r"\bmath\.(\w+)\(", tested))
        if missing:
            raise ValueError(f"Missing sparse operand calls for {sorted(missing)}")
        unary.stage(PKG, catalog)
        scalar.write_text(scalars.rewrite(scalar.read_text(), exports))
        operands.prepare(PKG)
        batch = PKG / "batch/functions.mojo"
        batch.write_text(declarations.rewrite_batch(operands.adapt(batch.read_text())))
    with scalar.open("a") as f:
        f.write("\n\n" + overloads)
    print(f"{len(names)} names, {overloads.count('def ')} batch overloads", flush=True)
    print("Generated overloads SHA-256", hashlib.sha256(overloads.encode()).hexdigest())
    pattern = re.compile(r"\bbatch\.(" + "|".join(names) + r")\(")
    seen = set()
    for suite in ("batch_math", "batch_promotions", "batch_functions"):
        test = (ROOT / f"tests/test_{suite}.mojo").read_text()
        seen.update(pattern.findall(test))
        rewritten, count = pattern.subn(r"unified.\1(", test)
        (OUT / f"test_root_{suite}.mojo").write_text(
            rewritten.replace("from std.testing", "import apn_mojo as unified\nfrom std.testing", 1)
        )
        print(suite, count, "root call sites")
    if seen != set(names):
        raise ValueError(f"Missing call sites for {sorted(set(names) - seen)}")
