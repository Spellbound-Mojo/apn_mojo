"""Generate Option B batch declarations from scalar contracts.

The existing declarations are compatibility checks and documentation donors.
No overload, operand, control or forwarding call is discovered from source.
"""

from collections import Counter
from dataclasses import dataclass
import re

from catalog import Function, Unary, contracts
from operands import COPY, TYPES, joined, result_types


@dataclass(frozen=True)
class Overload:
    op: Function
    explicit: bool = False

    @property
    def axes(self):
        return TYPES[:len(self.op.names)]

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

    def header(self, *, root=False, sparse=False):
        single = len(self.axes) == 1
        gate = ""
        element = "T"
        if single:
            if sparse or root:
                element = "V.Element"
                generic = ["V: _UnaryBatch" if sparse else "V: _BatchShape"]
                args = [f"{self.op.names[0]}: V"]
                if not sparse:
                    gate = " where V == Batch[V.Element]"
            else:
                generic = [f"T: {COPY}"]
                args = [f"{self.op.names[0]}: Batch[T]"]
        else:
            trait = "_MathInput" if sparse else "_MapArgument"
            generic = [f"{t}: {trait} & {COPY}" for t in self.axes]
            args = [f"{name}: {t}" for name, t in zip(self.op.names, self.axes)]
            if root:
                test = "_Lifted" if sparse else "_Batched"
                gate = " where (" + " or ".join(f"{test}[{t}]" for t in self.axes) + ")"
        if self.explicit:
            generic.append("C: ImplicitlyCopyable")
        if self.op.policy == "root":
            args.append("n: Int")
        controls = self.controls(element)
        if controls:
            args += ["*", *controls]
        leaf = self.result(element)
        if sparse and single:
            out = f"_Stored[V, {leaf}]"
        elif sparse:
            out = f"_Result[{leaf}, {joined(self.axes)}]"
        else:
            out = f"Batch[{leaf}]"
        if self.op.policy == "pair":
            out = f"Tuple[{out}, {out}]"
        return f"def {self.op.name}[{joined(generic)}, //]({joined(args)}) raises -> {out}{gate}:"

    def forward(self, sparse):
        args = list(self.op.names)
        if len(args) == 1 and not sparse:
            args[0] = f"rebind[Batch[V.Element]]({args[0]})"
        if self.op.policy == "root":
            args.append("n")
        for control in self.controls("V.Element"):
            key = control.split(":")[0]
            args.append(f"{key}={key}")
        return self.header(root=True, sparse=sparse) + f"\n    return _batch_{self.op.name}({joined(args)})"


def overloads():
    for op in contracts():
        if isinstance(op, Unary):
            op = Function(op.name, ("value",), "pair" if len(op.outputs) == 2 else "unary", ("values",))
        yield Overload(op)
        if op.policy in ("arithmetic", "ordered", "clip", "reciprocal"):
            yield Overload(op, True)


def normalized(s):
    return "".join(s.split()).replace(",)", ")").replace(",]", "]")


def additions(exports, sparse):
    records = list(overloads())
    expected = {n.split(".")[1]: d["overloads"] for n, d in exports.items()
                if d["provider"] == "batch/functions" and n != "batch.where"}
    actual = Counter(normalized(record.header()) for record in records)
    reviewed = Counter(normalized(d["signature"]) for cases in expected.values() for d in cases)
    if actual != reviewed:
        raise ValueError(f"Batch inventory mismatch. Generated {list(actual-reviewed)[:3]}, reviewed {list(reviewed-actual)[:3]}")
    names = sorted({record.op.name for record in records})
    extra = "    _Stored, _Result, _Lifted,\n" if sparse else ""
    imports = """from ._traits import _MapArgument
from ..batch.value import _BatchShape, Batch
from ..batch.functions import (
    _Batched, _Mapped, _ContextOf, _Pair, _Triple, _Quadruple, _Arithmetic,
    _WithContext, _MagnitudeContext, _Magnitude, _Clipped,
""" + extra + "\n".join(f"    {name} as _batch_{name}," for name in names) + "\n)"
    if sparse:
        imports += "\nfrom ..batch.value import _UnaryBatch\nfrom ._traits import _MathInput"
    return "\n\n\n".join([imports, *(r.forward(sparse) for r in records)]) + "\n", names


def sparse_arithmetic(record, body):
    # The fast dense operators already call these scalar operations. Sparse
    # arithmetic can feed them directly to the same mapper as all other math.
    name = record.op.name
    leaf = record.result("T")
    return f"""
    comptime Result = _Result[{leaf}, A, B]
    comptime if (_Sparse[A] or _Sparse[B]) and not _Balls[{leaf}]:
        comptime if _FamilyOf[A] == Integer and _FamilyOf[B] == Integer:
            return rebind_var[Result](_map2[_no_context[_integer_{name}]](a, b, _ComplexContextArgument()))
        elif {leaf} == Rational:
            return rebind_var[Result](_map2[_no_context[_rational_{name}]](a, b, _ComplexContextArgument()))
        elif {leaf} == Complex:
            return rebind_var[Result](_map2[_complex_{name}](a, b, _ComplexContextArgument()))
        else:
            return rebind_var[Result](_map2[_float_{name}](a, b, Optional[ArithmeticContext]()))
    else:
        {body.strip()}"""


def selector(record):
    """Render direct family calls. Keep specialized promotion bodies in Mojo."""
    op = record.op
    name = op.name
    policy = op.policy
    args = list(op.names)
    if policy in ("real", "order", "riemann", "power", "integer_power"):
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
            return f"return _arithmetic[{integer}, _{name.upper()}, _ball_{name}, _complex_ball_{name}](a, b)"
        dispatch, families = "_rounded_arithmetic", ["float", "complex", "ball", "complex_ball"]
    else:
        return None
    if record.controls("T"):
        args.append("context")
    kernels = joined(f"_{family}_{name}" for family in families)
    return f"return {dispatch}[{kernels}]({joined(args)})"


def lifted_body(record, body):
    call = selector(record)
    if call:
        if normalized(call) != normalized(body):
            raise ValueError(f"Review the family selector for {record.op.name}")
        body = "\n    " + call
    if len(record.axes) == 1:
        body = body.replace("rebind_var[Batch[", "rebind_var[_Stored[V, ")
        body = body.replace("_Pair[Batch[T], Integer]", "_Pair[V, Integer]")
        if re.search(r"\bT\b", body):
            body = "\n    comptime T = V.Element" + body
        return body
    if record.op.policy == "arithmetic" and not record.explicit:
        body = sparse_arithmetic(record, body)
    else:
        body = result_types(body, record.axes)
    # Alignment is a separate operation. Reject it before specializing
    # callbacks, so the error comes from the requested operation.
    axes = record.axes
    invalid = " or ".join(f"(_Sparse[{t}] and _Lifted[{u}])" for t in axes for u in axes if t != u)
    return f"""
    comptime assert not ({invalid}), (
        "{record.op.name} takes one SparseBatch with scalar operands. "
        "For small inputs, convert explicitly with to_dense(max_elements=...)."
    )""" + body


def rewrite_batch(source):
    expected = {normalized(r.header()): r for r in overloads() if r.op.policy not in ("unary", "pair")}
    # The public overloads use the existing family selectors. Preserve the
    # numerical dispatch bodies and change only their result storage.
    def replace(match):
        header, doc, body = match.groups()
        record = expected.pop(normalized(header), None)
        if not record:
            return match[0]
        if len(record.axes) == 1:
            doc = doc.replace("T: The element type", "V: The batch type")
        return record.header(sparse=True) + doc + lifted_body(record, body)
    source = re.sub(r'^(def [a-z]\w*\[[^"]+?raises -> [^:]+:)(\s*""".*?""")(.*?)(?=\n\n\n|\Z)',
                    replace, source, flags=re.S | re.M)
    if expected:
        raise ValueError(f"Missing catalog declarations {list(expected)[:3]}")
    return source
