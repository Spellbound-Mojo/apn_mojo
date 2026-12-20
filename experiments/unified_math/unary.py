"""Derive storage-independent unary overloads from the root scalar declarations."""

import re
import subprocess
from pathlib import Path


# Match the two existing rounded dispatch shapes. Require the scalar argument,
# context, return type and direct family call to agree. No name allowlist.
REAL = ("float", "ball")
ALL = (*REAL, "complex", "complex_ball")
FORMS = {
    "float": ("_FloatArgument", "Optional[ArithmeticContext] = None", "Float"),
    "ball": ("Ball", "Optional[BallContext] = None", "Ball"),
    "complex": ("Complex", "_ComplexContextArgument = _ComplexContextArgument()", "Complex"),
    "complex_ball": ("ComplexBall", "Optional[BallContext] = None", "ComplexBall"),
}


def contracts(source):
    """Read the scalar declarations before the generated batch overloads."""
    found = {}
    for block in re.split(r"(?=^def )", source, flags=re.M):
        header, _, body = block.partition(':\n')
        name = re.match(r"def (\w+)\(", header)
        if not name:
            continue
        name = name[1]
        header = " ".join(header.split()).replace("( ", "(").replace(" )", ")")
        for family, (argument, context, result) in FORMS.items():
            if header == f"def {name}(value: {argument}, *, context: {context}) raises -> {result}":
                call = f"_{family}_{name}"
                if f"    return {call}(value, context=context)\n" not in body:
                    raise ValueError(f"Review scalar adapter for {family}.{name}")
                found.setdefault(name, {})[family] = call
    for name, functions in found.items():
        if "float" not in functions:
            continue
        families = ALL if functions.keys() == set(ALL) else REAL
        if functions.keys() != set(families):
            raise ValueError(f"Unsupported scalar family combination for {name}")
        dispatch = "_unary" if families == ALL else "_real_unary"
        yield name, f"{dispatch}[{', '.join(functions[k] for k in families)}](values, context)"


def signature(name):
    return f"""def {name}[V: _UnaryBatch, //](
    values: V, *, context: _ContextOf[V.Element] = _ContextOf[V.Element](),
) raises -> _UnaryResult[V]:"""


def stage(package, catalog):
    """Generalize the existing family selector and emit one body per operation."""
    patch = Path(__file__).with_suffix(".patch")
    subprocess.run(["patch", "--batch", "--fuzz=0", "-p0", "-d", package, "-i", patch.resolve()], check=True)
    functions = package / "batch/functions.mojo"
    batch = functions.read_text()
    for name, call in catalog.items():
        # Validate the old dense implementation before replacing its signature.
        start = batch.index(f"def {name}[")
        end = batch.index("\n\n\n", start)
        header, doc, tail = batch[start:end].split('"""')
        if "values: Batch[T]" not in header or tail.strip() != f"return {call}":
            raise ValueError(f"Scalar and dense declarations disagree for {name}")
        doc = doc.replace("T: The element type", "V: The dense or sparse batch type")
        body = signature(name) + '\n    """' + doc + '"""\n    return ' + call
        batch = batch[:start] + body + batch[end:]
    functions.write_text(batch)
    print(f"{len(catalog)} lifted scalar names", ", ".join(sorted(catalog)))
