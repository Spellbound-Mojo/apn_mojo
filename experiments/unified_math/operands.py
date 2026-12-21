"""Bind all scalar operands of an elementwise operation to its single sparse input.

Only callback arity varies. The dense mapper still owns broadcasting, and
sparse._map still owns indexing, scheduling, error order and collection.
"""

import re

TYPES = "ABDE"
ARGS = "abde"
PARAMS = "VWXY"
COPY = "ImplicitlyCopyable & Deinitable"
ELEMENT = "_BatchElement & " + COPY


def joined(items):
    return ", ".join(items)


def mapper(n):
    types, args, params = TYPES[:n], ARGS[:n], PARAMS[:n]
    operands = joined(f"{t}: _MathInput & {COPY}" for t in types)
    generic = joined(f"{p}: {COPY}" for p in params)
    variables = joined(f"{v}: {t}" for v, t in zip(args, types))
    callback = f"function: def({joined(params)}, /, *, context: C) raises thin -> R"
    frame = f"Tuple[{joined(types)}, C]"
    inputs = joined(f"_operand[{p}](element, context[{i}])" for i, p in enumerate(params))
    result = f"_Result[R, {joined(types)}]"
    binding = f"_bound{n}[T, {joined(types)}, {joined(params)}, C, R, function]"
    branches = []
    for t, v in zip(types, args):
        condition = "comptime if" if not branches else "elif"
        branches.append(f"""    {condition} _Sparse[{t}]:
        comptime T = downcast[_FamilyOf[{t}], _BatchElement & ImplicitlyCopyable & Deinitable]
        ref source = rebind[SparseBatch[T]]({v})
        var mapped = _map[T, T, {frame}, R, {binding}](source, ({joined(args)}, context))
        return rebind_var[Output](_collect[R, 0](source, mapped))""")
    dense = joined(f"_dense({v})" for v in args)
    return f"""def _bound{n}[
    T: {ELEMENT}, {operands},
    {generic}, C: {COPY}, R: {ELEMENT},
    {callback},
](element: T, /, *, context: {frame}) raises -> R:
    return function({inputs}, context=context[{n}])


def _map{n}[
    {generic},
    C: {COPY} & Defaultable, R: {ELEMENT},
    {operands}, //,
    {callback},
]({variables}, context: C) raises -> {result} where _Context[C]:
    comptime Output = {result}
{chr(10).join(branches)}
    else:
        return rebind_var[Output](_dense{n}[function]({dense}, context))"""


SUPPORT = """from ..common._traits import _MathInput
from .sparse import _map, _collect
from ..integer.math import add as _integer_add, subtract as _integer_subtract, multiply as _integer_multiply, divide as _integer_divide
from ..rational.math import add as _rational_add, subtract as _rational_subtract, multiply as _rational_multiply, divide as _rational_divide
from .mapping import _scalar_argument


comptime _Sparse[V: AnyType] = conforms_to(V, _UnaryBatch) and not conforms_to(V, _MapArgument)
comptime _Lifted[V: AnyType] = conforms_to(V, _UnaryBatch)
comptime _Result[
    R: ImplicitlyCopyable & Deinitable, A: AnyType, B: AnyType, D: AnyType = Integer, E: AnyType = Integer,
] = (SparseBatch[downcast[R, _BatchElement & ImplicitlyCopyable & Deinitable]]
     if _Sparse[A] or _Sparse[B] or _Sparse[D] or _Sparse[E] else Batch[R])


def _dense[T: _MathInput & ImplicitlyCopyable & Deinitable, //](
    ref value: T,
) -> ref[value] downcast[T, _MapArgument & ImplicitlyCopyable & Deinitable]:
    return rebind[downcast[T, _MapArgument & ImplicitlyCopyable & Deinitable]](value)


def _operand[
    T: ImplicitlyCopyable & Deinitable, V: _MathInput & ImplicitlyCopyable & Deinitable,
    E: _BatchElement & ImplicitlyCopyable & Deinitable,
](element: E, original: V) raises -> T:
    comptime if _Sparse[V]:
        return _scalar_argument[T](element)
    else:
        return _scalar_argument[T](original)
"""


def result_types(text, types):
    """Change the output container of a family selector without changing its policy."""
    # Only the return type and rebind targets are containers. Match their
    # delimiters so nested promotion formulas stay opaque to the generator.
    def wrap(m):
        return f"{m[1]}_Result[{m[2]}, {joined(types)}]"

    return re.sub(r"(-> |rebind_var\[)Batch\[(.+?)\](?=:|\]\()", wrap, text)


def adapt(source):
    # Only these internal selectors carry storage from the input to _mapN.
    names = {"_binary": 2, "_real_binary": 2, "_real_ternary": 3, "_real_quaternary": 4,
             "_ordered": 2, "_ordered_with": 2, "_rounded_arithmetic": 2, "_arithmetic": 2}
    source = source.replace("# The family of an argument:", SUPPORT + "\n\n# The family of an argument:")
    source = source.replace("else _ElementOf[V]", "else downcast[V, _UnaryBatch].Element if _Sparse[V] else _ElementOf[V]", 1)
    for n in (2, 3, 4):
        source = source.replace(f"def _map{n}[", mapper(n) + f"\n\n\ndef _dense{n}[", 1)
    for name, n in names.items():
        start = source.index(f"def {name}[")
        end = source.index("\n\n\n", start)
        old = source[start:end]
        new = result_types(old, TYPES[:n]).replace("_MapArgument &", "_MathInput &")
        if name == "_arithmetic":
            new = new.replace("return _operator[operation, R](a, b)",
                              "return rebind_var[_Result[R, A, B]](_operator[operation, R](_dense(a), _dense(b)))")
        source = source[:start] + new + source[end:]
    start = source.index("def _integral[")
    end = source.index("\n\n\n", start)
    old = source[start:end]
    new = old.replace(f"T: {COPY}, //,", "V: _UnaryBatch, //,").replace("values: Batch[T]", "values: V")
    new = new.replace("-> Batch[Integer]:", "-> _Stored[V, Integer]:\n    comptime T = V.Element")
    return source[:start] + new + source[end:]


def prepare(package):
    traits = package / "common/_traits.mojo"
    traits.write_text(traits.read_text().replace("trait _MapArgument:", """trait _MathInput:
    \"\"\"An operand for lifted math. Only _MapArgument values can enter dense vmap.\"\"\"
    pass


trait _MapArgument(_MathInput):"""))
