"""Render the scalar overloads of the non-uniform catalog policies."""

from collections import Counter
import re

from catalog import REAL, REAL_COMPLEX, additional_contracts
from declarations import normalized

FLOAT, BALL, COMPLEX, COMPLEX_BALL = REAL_COMPLEX


def adapters(op):
    """Produce the public declarations and the scalar kernel each must call."""
    policy, name = op.policy, op.name
    arity = len(op.operands)
    exact = policy in ("arithmetic", "ordered", "clip", "integral", "reciprocal")

    def case(module, operands, result, context=None, *, disambiguate=False):
        params = [f"{n}: {t}" for n, t in zip(op.operands, operands, strict=True)]
        args = list(op.operands)
        keywords = []
        if policy == "root":
            params.append("n: Int")
            args.append("n")
        if policy == "branch":
            keywords.append("k: Int = 0")
            args.append("k=k")
        if policy == "comb":
            keywords.append("repetition: Bool = False")
        if context:
            keywords.append(f"context: {context.context}")
            args.append("context=context")
        if disambiguate:
            params.append("*__disambiguate: NoneType")
        elif keywords:
            params.append("*")
        if policy == "riemann":
            args.insert(1, "Integer(1)")
        header = f"def {name}({', '.join(params + keywords)}) raises -> {result}:"
        call = f"_{module}_{name}({', '.join(args)})"
        # decouple.py moves the two constant-argument specializations below
        # both namespaces after checking the original scalar declarations.
        if policy == "comb":
            call = f"_integer_comb(N + k - 1, k) if repetition else {call}"
        return header, f"return {call}"

    if policy == "comb":
        yield case("integer", ["Integer"] * 2, "Integer")
        return
    if policy in ("component", "angle", "magnitude"):
        if policy == "magnitude":
            yield "def abs(value: IntLiteral) -> Integer:", "return _stdlib_abs(Integer(value))"
            yield "def abs[T: Absable](value: T) -> T:", "return _stdlib_abs(value)"
            yield case("ball", ["Ball"], "Ball", BALL)
        for module, operand, magnitude, context in (
            ("complex", "Complex", "Float", FLOAT),
            ("complex_ball", "ComplexBall", "Ball", BALL),
            ("exact_complex", "ExactComplex", "Rational", None),
        ):
            if policy == "component":
                yield case(module, [operand], operand if name == "conjugate" else magnitude)
            elif context:
                yield case(module, [operand], magnitude, context)
        return
    if exact:
        output = "Rational" if name in ("divide", "reciprocal") else "Integer"
        yield case("integer", ["Integer"] * arity, output)
        yield case("rational", ["Rational"] * arity, "Integer" if policy == "integral" else "Rational",
                   disambiguate=True)
        if policy == "integral":
            yield case("float", ["Float"], "Integer")
            return
    if policy == "reciprocal":
        yield case("exact_complex", ["ExactComplex"], "ExactComplex")
    families = REAL_COMPLEX if policy in ("arithmetic", "power", "integer_power", "reciprocal") else REAL
    for f in families:
        types = [f.operand] * arity
        if policy == "integer_power":
            types[1] = "Integer"
        if policy == "order":
            types[0] = "Integer"
        if f == BALL and arity >= 3:
            if policy == "clip":
                types[1:] = ["_BallArgument"] * (arity - 1)
            else:
                types[:-1] = ["_BallArgument"] * (arity - 1)
        yield case(f.module, types, f.result, f, disambiguate=exact and f == FLOAT)
        mixed_ball = f == BALL and policy in ("arithmetic", "ordered", "power", "real")
        if arity == 2 and (mixed_ball or (f == COMPLEX and policy == "arithmetic")):
            for side in range(2):
                mixed = types.copy()
                mixed[side] = f"_{f.result}Argument"
                yield case(f.module, mixed, f.result, f)


def rewrite(source, exports):
    """Generate from the catalog, checking each target against the reviewed API."""
    operations = list(additional_contracts())
    names = {op.name for op in operations}
    actual = [case for op in operations for case in adapters(op)]
    expected = {normalized(header): (header, body) for header, body in actual}
    inventory = Counter(normalized(x["signature"]) for name in names
                        for x in exports[f"apn_mojo.{name}"]["overloads"])
    generated = Counter(normalized(header) for header, _ in actual)
    if inventory != generated or len(expected) != len(actual):
        raise ValueError(f"Scalar inventory mismatch. Generated {list(generated-inventory)[:4]}, "
                         f"reviewed {list(inventory-generated)[:4]}")

    def replace(m):
        header, name, doc, body = m.groups()
        if name not in names:
            return m[0]
        signature, call = expected.pop(normalized(header))
        if call != body.strip():
            raise ValueError(f"Review the scalar target for {signature}: {body.strip()}")
        return f"{signature}{doc}    {call}"

    source = re.sub(r'^(def (\w+)[(\[][^"]*? -> \w+:)(\n    """.*?"""\n)(    return [^\n]+)$',
                    replace, source, flags=re.M | re.S)
    if expected:
        raise ValueError(f"Missing scalar declarations: {list(expected)[:3]}")
    print(f"{len(actual)} additional scalar adapters for {len(names)} names")
    return source
