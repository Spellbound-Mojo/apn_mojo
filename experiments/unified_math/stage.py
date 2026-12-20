"""Stage a temporary Option B package and root-spelling tests without editing src/ or tests/.

Only understands the signatures in this checkout. This is an experiment to
isolate overload resolution and ABI effects before designing a math catalog.
"""
import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

import unary

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "build/unified"
PKG = OUT / "apn_mojo"


def arguments(text):
    return re.findall(r"(\w+): ", text)


def additions(batch, catalog):
    imports = {}
    defs = []
    signature = r"^def ([a-z]\w*)\[([^]]+)\]\(([^)]*(?:\(\)[^)]*)?)\) raises -> [^:]+:"
    for match in re.finditer(signature, batch, re.M):
        name, parameters, args = match.groups()
        if name == "where":
            continue
        # Only a mapped operand can trigger the batch overload. Extra context
        # or branch parameters never affect that choice.
        types = re.findall(r"(\w+): _MapArgument", parameters)
        header = match[0]
        imports[name] = f"    {name} as _batch_{name},"
        if name in catalog:
            defs.append(unary.signature(name) + f"\n    return _batch_{name}(values, context=context)")
            continue
        if types:
            gate = " or ".join(f"_Batched[{t}]" for t in types)
            header = f"{header[:-1]} where ({gate}):"
        elif "Batch[T]" not in args:
            raise ValueError(header)
        else:
            # Infer the *actual* operand before considering a conversion to
            # rank zero. Batch[T] alone lets a scalar steal this overload.
            header = header.replace("T: ImplicitlyCopyable & Deinitable", "V: _BatchShape")
            header = re.sub(r"\bT\b", "V.Element", header.replace(": Batch[T]", ": V"))
            header = f"{header[:-1]} where V == Batch[V.Element]:"
        positional, _, keywords = args.partition("*")
        passed = arguments(positional) + [f"{k}={k}" for k in arguments(keywords)]
        if not types:
            passed[0] = f"rebind[Batch[V.Element]]({passed[0]})"
        defs.append(f"{header}\n    return _batch_{name}({', '.join(passed)})")
    # Independently check completeness against the reviewed public inventory.
    exports = json.loads((ROOT / "docs/public-exports.json").read_text())["exports"]
    expected = {
        name.split(".")[1]: len(entry["overloads"])
        for name, entry in exports.items()
        if entry["provider"] == "batch/functions" and name != "batch.where"
    }
    if imports.keys() != expected.keys() or len(defs) != sum(expected.values()):
        raise ValueError("Generated surface differs from the reviewed batch functions")
    preamble = """from ._traits import _MapArgument
from ..batch.value import _BatchShape, Batch
from ..batch.functions import (
    _Batched, _Mapped, _ContextOf, _Pair, _Triple, _Quadruple, _Arithmetic,
    _WithContext, _MagnitudeContext, _Magnitude, _Clipped,
""" + "\n".join(imports.values()) + "\n)"
    if catalog:
        preamble += "\nfrom ..batch.value import _UnaryBatch\nfrom ..batch.functions import _UnaryResult"
    return "\n\n\n".join([preamble, *defs]) + "\n", imports.keys()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sparse", action="store_true")
    args = parser.parse_args()
    # decouple.py adds this one generated module. Restore the staging area
    # without discarding any unrelated file in the user's build tree.
    (PKG / "common/_adapters.mojo").unlink(missing_ok=True)
    shutil.copytree(ROOT / "src/apn_mojo", PKG, dirs_exist_ok=True)
    scalar = PKG / "common/functions.mojo"
    catalog = dict(unary.contracts(scalar.read_text())) if args.sparse else {}
    overloads, names = additions((PKG / "batch/functions.mojo").read_text(), catalog)
    with scalar.open("a") as f:
        f.write("\n\n" + overloads)
    # The package must match the baseline byte for byte except the appended
    # API declarations. No alternative executor, mapper or kernel is allowed.
    original = ROOT / "src/apn_mojo"
    paths = {p.relative_to(original) for p in original.rglob("*.mojo")}
    if paths != {p.relative_to(PKG) for p in PKG.rglob("*.mojo")}:
        raise ValueError("Unexpected module in the staged package")
    for path in paths:
        suffix = ("\n\n" + overloads).encode() if PKG / path == scalar else b""
        if (PKG / path).read_bytes() != (original / path).read_bytes() + suffix:
            raise ValueError(f"Unexpected source change in {path}")
    if args.sparse:
        checked = (Path(__file__).parent / "test_sparse_unified.mojo").read_text()
        cases = set(re.findall(r"_check\(math\.(\w+)\(", checked))
        if not cases or cases != catalog.keys():
            raise ValueError(f"Review sparse test coverage for {sorted(cases ^ catalog.keys())}")
        unary.stage(PKG, catalog)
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
