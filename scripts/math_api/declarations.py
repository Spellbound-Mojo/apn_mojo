"""Lift scalar contracts into storage-aware signatures and dispatch calls."""

from dataclasses import dataclass

from catalog import Function, Unary, REAL_COMPLEX, contracts

TYPES = "ABDE"
COPY = "ImplicitlyCopyable & Deinitable"


def joined(items):
    return ", ".join(items)


@dataclass(frozen=True)
class Overload:
    op: Function
    explicit: bool = False
    families: tuple = ()

    @property
    def axes(self):
        return TYPES[:len(self.op.operands)]

    def result(self, element):
        policy = self.op.policy
        if policy == "arithmetic" or policy == "ordered":
            exact = "Rational" if self.op.name == "divide" and not self.explicit else "Integer"
            result = f"_Arithmetic[A, B, {exact}]"
        elif policy == "clip":
            result = "_Clipped[A, B, D]"
        elif policy in ("integral", "comb"):
            result = "Integer"
        elif policy == "reciprocal":
            result = element if self.explicit else f"Rational if {element} == Integer else {element}"
        elif policy == "component" and self.op.name == "conjugate":
            result = element
        elif policy in ("component", "angle", "magnitude"):
            result = f"_Magnitude[{element}]"
        elif len(self.axes) == 1:
            result = f"_Mapped[{element}]"
        else:
            family = {2: "_Pair", 3: "_Triple", 4: "_Quadruple"}[len(self.axes)]
            result = f"{family}[{joined(self.axes)}]"
        return f"_WithContext[{result}, C]" if self.explicit else result

    def controls(self, element):
        policy = self.op.policy
        if self.explicit:
            return ["context: C"]
        if policy in ("arithmetic", "ordered", "clip", "integral", "component", "reciprocal"):
            return []
        if policy == "comb":
            return ["repetition: Bool = False"]
        if policy in ("magnitude", "angle"):
            ctx = f"_MagnitudeContext[{element}]"
        else:
            family = element if len(self.axes) == 1 else self.result(element)
            ctx = f"_ContextOf[{family}]"
        return (["k: Int = 0"] if policy == "branch" else []) + [f"context: {ctx} = {ctx}()"]

    def header(self, *, root=False):
        single = len(self.axes) == 1
        gate = ""
        element = "V.Element"
        if single:
            generic = ["V: _UnaryBatch"]
            args = [f"{self.op.operands[0]}: V"]
        else:
            generic = [f"{t}: _MathInput & {COPY}" for t in self.axes]
            args = [f"{name}: {t}" for name, t in zip(self.op.operands, self.axes)]
            if root:
                gate = " where (" + " or ".join(f"_Lifted[{t}]" for t in self.axes) + ")"
        if self.explicit:
            generic.append("C: ImplicitlyCopyable")
        if self.op.policy == "root":
            args.append("n: Int")
        controls = self.controls(element)
        if controls:
            args += ["*", *controls]
        leaf = self.result(element)
        out = f"_Stored[V, {leaf}]" if single else f"_Result[{leaf}, {joined(self.axes)}]"
        if self.op.policy == "pair":
            out = f"Tuple[{out}, {out}]"
        return f"def {self.op.name}[{joined(generic)}, //]({joined(args)}) raises -> {out}{gate}:"

    def arguments(self):
        args = list(self.op.operands)
        if self.op.policy == "root":
            args.append("n")
        for control in self.controls("V.Element"):
            key = control.split(":")[0]
            args.append(f"{key}={key}")
        return joined(args)

    def forward(self):
        return f"return _batch_{self.op.name}({self.arguments()})"


def lift(op):
    if isinstance(op, Unary):
        policy = "pair" if len(op.outputs) == 2 else "unary"
        yield Overload(Function(op.name, ("value",), policy), families=op.families)
    else:
        yield Overload(op)
        if op.policy in ("arithmetic", "ordered", "clip", "reciprocal"):
            yield Overload(op, True)


def overloads():
    for op in contracts():
        yield from lift(op)


def imports():
    names = sorted({op.name for op in contracts()})
    return """from ._traits import _MathInput
from ..batch.value import _UnaryBatch
from ..batch.functions import (
    _Mapped, _ContextOf, _Pair, _Triple, _Quadruple, _Arithmetic,
    _WithContext, _MagnitudeContext, _Magnitude, _Clipped,
    _Stored, _Result, _Lifted,
""" + "\n".join(f"    {name} as _batch_{name}," for name in names) + "\n)"


def sparse_arithmetic(record, body):
    # The fast dense operators already call these scalar operations. Sparse
    # arithmetic can feed them directly to the same mapper as all other math.
    name = record.op.name
    leaf = record.result("T")
    return f"""
    comptime Result = _Result[{leaf}, A, B]
    comptime if (_Sparse[A] or _Sparse[B]) and not _Balls[{leaf}]:
        comptime if _FamilyOf[A] == Integer and _FamilyOf[B] == Integer:
            return rebind_var[Result](_map2[_no_context[_integer_{name}]](left, right, _ComplexContextArgument()))
        elif {leaf} == Rational:
            return rebind_var[Result](_map2[_no_context[_rational_{name}]](left, right, _ComplexContextArgument()))
        elif {leaf} == Complex:
            return rebind_var[Result](_map2[_complex_{name}](left, right, _ComplexContextArgument()))
        else:
            return rebind_var[Result](_map2[_float_{name}](left, right, Optional[ArithmeticContext]()))
    else:
        {body.strip()}"""


def selector(record):
    """Render direct family calls. Keep specialized promotion bodies in Mojo."""
    op = record.op
    name = op.name
    policy = op.policy
    args = list(op.operands)
    if record.families:
        dispatch = "_unary" if record.families == REAL_COMPLEX else "_real_unary"
        if policy == "pair":
            dispatch += "_pair"
        families = [family.module for family in record.families]
    elif policy in ("real", "order", "riemann", "power", "integer_power"):
        arity = {1: "unary", 2: "binary", 3: "ternary", 4: "quaternary"}[len(args)]
        complex_input = policy in ("power", "integer_power")
        dispatch = "_" + arity if complex_input else "_real_" + arity
        if policy == "riemann":
            name = "riemann"
        families = ["float", "ball"] + (["complex", "complex_ball"] if complex_input else [])
    elif policy == "integral":
        dispatch, families = "_integral", ["integer", "rational", "float"]
    elif policy == "ordered":
        dispatch = "_ordered_with" if record.explicit else "_ordered"
        families = ([] if record.explicit else ["integer", "rational"]) + ["float", "ball"]
    elif policy == "arithmetic":
        if not record.explicit:
            integer = "Rational" if name == "divide" else "Integer"
            return f"return _arithmetic[{integer}, _{name.upper()}, _ball_{name}, _complex_ball_{name}](left, right)"
        dispatch, families = "_rounded_arithmetic", ["float", "complex", "ball", "complex_ball"]
    else:
        return None
    if record.controls("T"):
        args.append("context")
    kernels = joined(f"_{family}_{name}" for family in families)
    return f"return {dispatch}[{kernels}]({joined(args)})"


def lifted_body(record):
    call = selector(record) or f"return _lift_{record.op.name}({record.arguments()})"
    body = "\n    " + call
    if len(record.axes) == 1:
        return body
    if record.op.policy == "arithmetic" and not record.explicit:
        body = sparse_arithmetic(record, body)
    # Alignment is a separate operation. Reject it before specializing
    # callbacks, so the error comes from the requested operation.
    axes = record.axes
    invalid = " or ".join(f"(_Sparse[{t}] and _Lifted[{u}])" for t in axes for u in axes if t != u)
    return f"""
    comptime assert not ({invalid}), (
        "{record.op.name} takes one SparseBatch with scalar operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )""" + body
