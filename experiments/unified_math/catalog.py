"""Scalar contracts for the staged mathematical namespace.

Mapped operands select a family. Rounded operations accept exact inputs
with an explicit context. Controls never participate in broadcasting.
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


ROUNDED_UNARY = (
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


def unary_contracts(operations=ROUNDED_UNARY):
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


@dataclass(frozen=True)
class Function:
    """One operation with its scalar arguments, batch names and lifting policy.

    Each operand participates in promotion and mapping. Controls such as k,
    n and repetition are deliberately absent from the operand list.
    """

    name: str
    operands: tuple[str, ...]
    policy: str
    batch_names: tuple[str, ...] = ()

    @property
    def names(self):
        return self.batch_names or self.operands


# Policies share the promotion rules in batch/functions. The two forms of
# zeta differ in arity. Exact arithmetic also has an explicit-context form.
ADDITIONAL = (
    *(Function(name, ("left", "right"), "arithmetic", ("a", "b"))
      for name in ("add", "subtract", "multiply", "divide")),
    *(Function(name, ("left", "right"), "ordered", ("a", "b"))
      for name in ("maximum", "minimum")),
    Function("clip", ("value", "a_min", "a_max"), "clip", ("values", "a_min", "a_max")),
    Function("reciprocal", ("value",), "reciprocal", ("values",)),
    Function("abs", ("value",), "magnitude", ("values",)),
    *(Function(name, ("value",), "integral", ("values",)) for name in ("floor", "ceil", "trunc", "round")),
    *(Function(name, ("value",), "component", ("values",)) for name in ("conjugate", "real", "imag")),
    Function("angle", ("value",), "angle", ("values",)),
    Function("pow_int", ("value", "exponent"), "integer_power", ("values", "exponent")),
    Function("pow", ("base", "exponent"), "power"),
    Function("rootn", ("value",), "root", ("values",)),
    Function("lambertw", ("value",), "branch", ("values",)),
    Function("atan2", ("y", "x"), "real"),
    Function("beta", ("a", "b"), "real"),
    Function("betaln", ("a", "b"), "real"),
    Function("poch", ("z", "m"), "real"),
    Function("zeta", ("x",), "riemann"),
    Function("zeta", ("x", "q"), "real"),
    Function("polygamma", ("n", "x"), "order"),
    Function("gammainc", ("a", "x"), "real"),
    Function("gammaincc", ("a", "x"), "real"),
    Function("hyp1f1", ("a", "b", "x"), "real"),
    Function("betainc", ("a", "b", "x"), "real"),
    Function("hyp2f1", ("a", "b", "c", "x"), "real"),
    Function("comb", ("N", "k"), "comb"),
)


POLICY_ARITIES = {
    "arithmetic": (2,), "ordered": (2,), "clip": (3,), "reciprocal": (1,),
    "integral": (1,), "component": (1,), "angle": (1,), "magnitude": (1,),
    "integer_power": (2,), "power": (2,), "root": (1,), "branch": (1,),
    "riemann": (1,), "real": (2, 3, 4), "order": (2,), "comb": (2,),
}


def additional_contracts(operations=ADDITIONAL):
    seen = set()
    unary = unary_contracts()
    for op in operations:
        key = op.name, len(op.operands)
        if key in seen or op.name in unary or not op.name.isidentifier():
            raise ValueError(f"Invalid or duplicate operation {key}")
        if len(op.operands) not in POLICY_ARITIES.get(op.policy, ()):
            raise ValueError(f"Invalid policy or arity for {key}")
        seen.add(key)
        for names in (op.operands, op.names):
            if (not 1 <= len(names) <= 4 or len(names) != len(op.operands)
                    or len(set(names)) != len(names) or not all(n.isidentifier() for n in names)):
                raise ValueError(f"Invalid operands for {key}")
        yield op


def contracts():
    """One record per scalar name and mapped arity, including both zeta forms."""
    return (*unary_contracts().values(), *additional_contracts())
