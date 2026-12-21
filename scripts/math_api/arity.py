"""Generate fixed-arity adapters that bind operands to the shared mappers."""

from declarations import COPY, TYPES, joined


def adapter(n):
    """Use the same argument order for scalar kernels, slots and dense axes."""
    axes = TYPES[:n]
    values = "VWXY"[:n]
    args = axes.lower()
    inputs = joined(f"{a}: _MathInput & {COPY}" for a in axes)
    dense = joined(f"{a}: _MapArgument & {COPY}" for a in axes)
    types = joined(f"{v}: {COPY}" for v in values)
    params = joined(f"{a}: {a.upper()}" for a in args)
    kernel = f"function: def({joined(values)}, /, *, context: C) raises thin -> R"
    reads = joined(f"_operand[{v}, {i}](element, context[{i}])" for i, v in enumerate(values))
    bound = f"{joined(axes)}, {joined(values)}, C, R, function"
    binding = f"({joined(args)}, context)"
    result = f"_Result[R, {joined(axes)}]"
    count = " + ".join(f"Int(_Sparse[{a}])" for a in axes)
    flags = [f"_Batched[{a}]" for a in axes]
    plan = {
        2: "_plan_pair(a, b)",
        3: "_BroadcastPlan(_BroadcastPlan.merge(_shape_of(a), _shape_of(b)), _shape_of(d))",
        4: "_BroadcastPlan(_BroadcastPlan.merge(_shape_of(a), _shape_of(b)), "
           "_BroadcastPlan.merge(_shape_of(d), _shape_of(e)))",
    }[n]
    single = "".join(f"""
    elif _Sparse[{a}]:
        comptime T = downcast[_FamilyOf[{a}], _BatchElement & {COPY}]
        ref source = rebind[SparseBatch[T]]({a.lower()})
        var mapped = _map[T, T, Tuple[{joined(axes)}, C], R, _bound{n}[T, {bound}]](source, {binding})
        return rebind_var[Output](_collect[R, 0](source, mapped))""" for a in axes)
    return f"""def _bound{n}[
    T: {COPY}, {inputs},
    {types}, C: {COPY}, R: _BatchElement & {COPY},
    {kernel},
](element: T, /, *, context: Tuple[{joined(axes)}, C]) raises -> R:
    return function({reads}, context=context[{n}])


def _map{n}[
    {types},
    C: {COPY} & Defaultable, R: _BatchElement & {COPY},
    {inputs}, //,
    {kernel},
]({params}, context: C) raises -> {result} where _Context[C]:
    comptime Output = {result}
    comptime if {count} > 1:
        var plan = _align(({joined(args)}))
        return rebind_var[Output](_map_aligned[_bound{n}[_AlignedSlots, {bound}]](
            plan^, {binding},
        )){single}
    else:
        return rebind_var[Output](_dense{n}[function]({joined(f"_dense({a})" for a in args)}, context))


def _dense{n}[
    {types},
    C: {COPY} & Defaultable, R: {COPY},
    {dense}, //,
    {kernel},
]({params}, context: C) raises -> Batch[R] where _Context[C]:
    comptime assert {" or ".join(flags)}, (
        "apn_mojo.batch functions need a batch argument; use the apn_mojo function of the same name for scalars."
    )
    var plan = {plan}
    var result = vmap[function](in_axes=_map_levels(plan, [{joined(flags)}]))(
        {joined(f"_mapped_operand({a}, plan)" for a in args)}, context=context,
    )
    return _mapped_result(plan, rebind_var[Batch[R]](result^))"""
