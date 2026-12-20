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


def sparse_rejection(name, header, types):
    """Reject sparse inputs for one unsupported mapped signature."""
    # Keep operand names, arity and keyword controls. Only a mapped operand
    # can select this overload. Sparse arguments never acquire _MapArgument.
    head = header.partition(" raises ->")[0]
    if types:
        head = head.replace("_MapArgument & ", "")
    else:
        head = head.replace("V: _BatchShape", "V: _UnaryBatch")
    gate = " or ".join(f"_Sparse[{t}]" for t in types or ["V"])
    # Preserve enough result structure for the diagnostic to survive
    # indexing and tuple unpacking. No result can actually be constructed.
    if types:
        result = "(" + "".join(f"{t} if _Sparse[{t}] else " for t in types[:-1]) + types[-1] + ")"
    elif " raises -> Tuple[" in header:
        result = "Tuple[_UnaryResult[V], _UnaryResult[V]]"
    else:
        result = "V"
    hint = ("Use sin(x) and cos(x) separately." if name == "sin_cos" else
            "For small inputs, convert explicitly with to_dense(max_elements=...).")
    # A rejected operation never uses a promoted numeric context. Expanding
    # _ContextOf[_Quadruple[...]] here can exhaust the precompiler's budget.
    # Accept the two existing ways of calling it, with and without context.
    heads = [head]
    if types and "context: _ContextOf[" in head:
        param = r"context: _ContextOf\[.+?\] = _ContextOf\[.+?\]\(\)"
        plain = re.sub(r", \*, " + param, "", head)
        explicit = re.sub(param, "context: C", head).replace("//", "C: ImplicitlyCopyable, //")
        if plain == head or "context: C" not in explicit:
            raise ValueError(head)
        heads = [plain, explicit]
    for signature in heads:
        yield (f"{signature} raises -> {result} where ({gate}):\n"
               f'    comptime assert False, "{name} does not support SparseBatch. {hint}"')


def additions(batch, catalog):
    imports = {}
    defs = []
    rejections = []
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
        if catalog:
            rejections.extend(sparse_rejection(name, header, types))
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
        preamble += "\nfrom ..batch.value import _UnaryBatch\nfrom ..batch.functions import _UnaryResult, _Sparse"
    return "\n\n\n".join([preamble, *defs]) + "\n", imports.keys(), rejections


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
    overloads, names, rejections = additions((PKG / "batch/functions.mojo").read_text(), catalog)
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
        guards = "\n\n\n".join(rejections)
        with (PKG / "batch/functions.mojo").open("a") as f:
            f.write("\n\n" + guards + "\n")
        with scalar.open("a") as f:
            f.write("\n\n" + guards + "\n")
        print(len(rejections), "sparse diagnostic signatures per namespace")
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
