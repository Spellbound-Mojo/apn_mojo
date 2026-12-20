"""Scalar contracts for rounded unary operations in the staged namespace.

The operand selects a family. Integer and Rational inputs use the Float
adapter with an explicit context. Context is always a keyword control.
Kernels live in the corresponding family module and keep the public name.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Family:
    module: str
    operand: str
    context: str
    result: str


REAL = (
    Family("float", "_FloatArgument", "Optional[ArithmeticContext] = None", "Float"),
    Family("ball", "Ball", "Optional[BallContext] = None", "Ball"),
)
REAL_COMPLEX = REAL + (
    Family("complex", "Complex", "_ComplexContextArgument = _ComplexContextArgument()", "Complex"),
    Family("complex_ball", "ComplexBall", "Optional[BallContext] = None", "ComplexBall"),
)


@dataclass(frozen=True)
class Unary:
    name: str
    families: tuple[Family, ...]
    outputs: tuple[str, ...] = ("value",)


OPERATIONS = (
    Unary("sqrt", REAL_COMPLEX),
    Unary("exp", REAL_COMPLEX),
    Unary("expm1", REAL),
    Unary("exp2", REAL),
    Unary("log", REAL_COMPLEX),
    Unary("log1p", REAL),
    Unary("log2", REAL),
    Unary("log10", REAL),
    Unary("sin", REAL_COMPLEX),
    Unary("cos", REAL_COMPLEX),
    Unary("tan", REAL_COMPLEX),
    Unary("sin_cos", REAL, ("sin", "cos")),
    Unary("atan", REAL_COMPLEX),
    Unary("asin", REAL_COMPLEX),
    Unary("acos", REAL_COMPLEX),
    Unary("sinh", REAL_COMPLEX),
    Unary("cosh", REAL_COMPLEX),
    Unary("tanh", REAL_COMPLEX),
    Unary("asinh", REAL_COMPLEX),
    Unary("acosh", REAL_COMPLEX),
    Unary("atanh", REAL_COMPLEX),
    Unary("gamma", REAL),
    Unary("gammaln", REAL),
    Unary("digamma", REAL),
    Unary("erf", REAL),
    Unary("erfc", REAL),
    Unary("erfi", REAL),
    Unary("erfinv", REAL),
    Unary("expi", REAL),
    Unary("sici", REAL, ("Si", "Ci")),
    Unary("shichi", REAL, ("Shi", "Chi")),
    Unary("fresnel", REAL, ("S", "C")),
    Unary("ndtr", REAL),
    Unary("log_ndtr", REAL),
    Unary("ndtri", REAL),
)


def contracts(operations=OPERATIONS):
    """Reject incomplete or unsupported records before writing any overloads."""
    result = {}
    for op in operations:
        if not op.name.isidentifier() or op.name in result:
            raise ValueError(f"Invalid or duplicate operation {op.name!r}")
        arity = len(op.outputs)
        if (op.families, arity) not in ((REAL, 1), (REAL_COMPLEX, 1), (REAL, 2)):
            raise ValueError(f"Unsupported family or result contract for {op.name}")
        if len(set(op.outputs)) != arity or not all(o.isidentifier() for o in op.outputs):
            raise ValueError(f"Invalid result labels for {op.name}")
        result[op.name] = op
    return result
