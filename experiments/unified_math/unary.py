"""Render rounded scalar adapters and their storage-independent batch overloads."""

import re
import shutil
import subprocess
from pathlib import Path

from catalog import REAL_COMPLEX


def result(op, leaf):
    return leaf if len(op.outputs) == 1 else f"Tuple[{leaf}, {leaf}]"


def kernel(op, family):
    return f"_{family.module}_{op.name}"


def scalar(op, family):
    header = (f"def {op.name}(value: {family.operand}, *, context: {family.context}) "
              f"raises -> {result(op, family.result)}:")
    return header, f"return {kernel(op, family)}(value, context=context)"


def signature(op):
    return f"""def {op.name}[V: _UnaryBatch, //](
    values: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element](),
) raises -> {result(op, "_UnaryResult[V]")}:"""


def call(op):
    selector = "_unary" if op.families == REAL_COMPLEX else "_real_unary"
    if len(op.outputs) == 2:
        selector += "_pair"
    kernels = ", ".join(kernel(op, family) for family in op.families)
    return f"return {selector}[{kernels}](values, context)"


def normalized(header):
    return " ".join(header.split()).replace("( ", "(").replace(" )", ")")


def rewrite(source, catalog, *, batch):
    """Replace reviewed adapters in place, retaining their public documentation.

    The catalog determines what to emit. Reading the old declarations only
    locates their docstrings and verifies compatibility with this checkout.
    """
    expected = {}
    for op in catalog.values():
        if batch:
            header = (f"def {op.name}[T: ImplicitlyCopyable & Deinitable, //]("
                      "values: Batch[T], *, context: _ContextOf[T] = _ContextOf[T](),"
                      f") raises -> {result(op, 'Batch[_Mapped[T]]')}:")
            expected[header] = (signature(op), call(op))
        else:
            for family in op.families:
                header, body = scalar(op, family)
                expected[header] = (header, body)

    blocks = source.split("\n\n\n")
    for i, block in enumerate(blocks):
        match = re.match(r"def (\w+)[(\[]", block)
        if not match or match[1] not in catalog:
            continue
        header, doc, body = block.split('"""')
        original = normalized(header)
        if original not in expected:
            raise ValueError(f"Unexpected overload for {match[1]}: {original}")
        new_header, new_body = expected.pop(original)
        if body.strip() != new_body:
            raise ValueError(f"Review the kernel for {original}")
        if batch:
            doc = doc.replace("T: The element type", "V: The dense or sparse batch type")
        blocks[i] = f'{new_header}\n    """{doc}"""\n    {new_body}'
    if expected:
        raise ValueError(f"Missing catalog adapters: {list(expected)}")
    return "\n\n\n".join(blocks)


def stage(package, catalog):
    """Adapt storage once, then generate all the typed scalar and batch bodies."""
    patch = Path(__file__).with_suffix(".patch")
    subprocess.run(["patch", "--batch", "--fuzz=0", "-p0", "-d", package, "-i", patch.resolve()], check=True)
    tools = patch.parent
    shutil.copyfile(tools / "sparse_mask.mojo", package / "batch/sparse_mask.mojo")
    with (package / "batch/sparse.mojo").open("a") as f:
        f.write("\n\n" + (tools / "predicates.mojo").read_text())
    for prefix in ("", "batch/"):
        with (package / prefix / "__init__.mojo").open("a") as f:
            module = ".sparse_mask" if prefix else ".batch.sparse_mask"
            f.write(f"\nfrom {module} import SparseMask\n")
    for module in ("common", "batch"):
        path = package / module / "functions.mojo"
        path.write_text(rewrite(path.read_text(), catalog, batch=module == "batch"))
    print(f"{len(catalog)} lifted operations from {sum(len(op.families) for op in catalog.values())} scalar adapters")
