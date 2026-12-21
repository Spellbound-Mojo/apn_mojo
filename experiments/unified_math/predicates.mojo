# Staged in batch/sparse.mojo with the other sparse_map overloads.
def _collect_mask[E: _BatchElement & ImplicitlyCopyable & Deinitable, //](
    source: SparseBatch[E], mapped: _Values[Bool],
) raises -> SparseMask:
    ref data = source._data[]
    # A fully explicit input needs no extra call. Use False as the encoding
    # default in that case, even when there are no positions.
    var fill = mapped[data.gap] if data.gap < data.size else False
    var indices = List[Int]()
    for i in range(len(data.indices)):
        if mapped[i if i < data.gap else i + 1] != fill:
            _ = _checked_count(_checked_sum(len(indices), 1), size_of[Int]())
            indices.append(data.indices[i])
    return SparseMask(_exceptions=_Exceptions(source.shape(), data.size, indices^), fill=fill)


def sparse_map[
    E: _BatchElement & ImplicitlyCopyable & Deinitable, T: ImplicitlyCopyable & Deinitable, //,
    function: def(T) raises thin -> Bool,
](source: SparseBatch[E]) raises -> SparseMask:
    """Lift a pure predicate over the same ordered work as numeric callbacks."""
    return _collect_mask(source, _map[E, T, Bool, Bool, _without_context[T, Bool, function]](source, False))


def sparse_map[
    E: _BatchElement & ImplicitlyCopyable & Deinitable, T: ImplicitlyCopyable & Deinitable,
    C: ImplicitlyCopyable & Deinitable & Defaultable, //,
    function: def(T, /, *, context: C) raises thin -> Bool,
](source: SparseBatch[E], *, context: C = C()) raises -> SparseMask where _Context[C]:
    """Lift a predicate with its scalar context."""
    return _collect_mask(source, _map[E, T, C, Bool, function](source, context))
