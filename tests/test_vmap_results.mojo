"""Result collection preserves borrowing, cleanup and family-independent mapping."""

from std.testing import TestSuite, assert_equal, assert_true, assert_raises
from apn_mojo import ArithmeticContext, Batch, Integer, Ball, Mask, vmap


def _owners(x: Integer) -> Tuple[Integer, Bool]:
    return (Integer(x._storage[Integer._Shared].count()), True)


def _pair_owners(x: Integer, y: Integer) -> Tuple[Integer, Integer]:
    return (Integer(x._storage[Integer._Shared].count()), Integer(y._storage[Integer._Shared].count()))


def _optional_owners(x: Integer) -> Optional[Integer]:
    return Integer(x._storage[Integer._Shared].count())


def test_tuple_and_optional_results_keep_arguments_borrowed() raises:
    var values = Batch[Integer]([Integer(i + 1) << 200 for i in range(63)])
    var ones = [Integer(1) for _ in range(63)]
    for forced in [False, True]:
        var size: Optional[Int] = 63 if forced else None
        var unary = vmap[_owners](axis_size=size)(values[::-1])
        var binary = vmap[_pair_owners](axis_size=size)(values, values[::-1])
        var optional = vmap[_optional_owners](axis_size=size)(values)
        assert_equal(unary[0].to_list(), ones)
        assert_true(unary[1].all())
        assert_equal(binary[0].to_list(), ones)
        assert_equal(binary[1].to_list(), ones)
        assert_equal(optional[0].to_list(), ones)
        assert_true(optional[1].all())


def _retained(x: Integer, marker: Integer) raises -> Tuple[Integer, Integer, Bool]:
    var copy = x
    if copy == marker:
        raise Error("tuple callback failed")
    return (copy, x, True)


def test_tuple_failures_release_partial_results_and_keep_destination() raises:
    var values = Batch[Integer]([Integer(i + 1) << 200 for i in range(17)])
    var destination = (Batch[Integer]([91]), Batch[Integer]([92]), Mask([False]))
    for forced in [False, True]:
        var size: Optional[Int] = 17 if forced else None
        for index in range(17):
            with assert_raises(contains=String("vmap failed at mapped index ", index, ": tuple callback failed")):
                destination = vmap[_retained](in_axes=(0, None), axis_size=size)(values, values[index])
            assert_equal(destination[0].to_list(), [Integer(91)])
            assert_equal(destination[1].to_list(), [Integer(92)])
            assert_equal(destination[2].to_list(), [False])
            assert_equal(vmap[_owners]()(values)[0].to_list(), [Integer(1) for _ in range(17)])
    var kept = vmap[_retained](in_axes=(0, None))(values[::-1], Integer(0))
    _ = values^
    for i in range(17):
        assert_equal(kept[0][i], Integer(17 - i) << 200)
        assert_equal(kept[1][i], kept[0][i])
    assert_true(kept[2].all())


def _changing_mask(x: Integer) raises -> Tuple[Integer, Mask]:
    return (x, Mask([True, False]) if x == 2 else Mask([True]))


def test_failure_in_later_result_leaf_releases_earlier_leaves() raises:
    var wide = Integer(1) << 200
    var values = Batch[Integer]([wide, 2, 3])
    var owners = wide._storage[Integer._Shared].count()
    var destination = (Batch[Integer]([91]), Mask([False], shape=[1, 1]))
    with assert_raises(contains="vmap failed at mapped index 1: Mapped function returned inconsistent mask shapes"):
        destination = vmap[_changing_mask]()(values)
    assert_equal(destination[0].to_list(), [Integer(91)])
    assert_equal(destination[1].shape(), [1, 1])
    assert_equal(destination[1].to_list(), [False])
    assert_equal(wide._storage[Integer._Shared].count(), owners)
    assert_equal(values[0], wide)


def _ball_parts(x: Ball) raises -> Tuple[Ball, Integer, Bool]:
    return (x, x.midpoint().floor(), x.is_exact())


def _ball_tuple(parts: Tuple[Ball, Integer, Bool]) raises -> Tuple[Ball, Integer, Bool]:
    return (parts[0], parts[1], parts[2])


def test_ball_tuple_outputs_keep_nested_axes_and_empty_shapes() raises:
    var values = Batch[Ball]([Ball(i) for i in range(6)]).reshape([2, 3])
    var marks = Mask([True, False, True, False, True, False], shape=[2, 3])
    for forced in [False, True]:
        var size: Optional[Int] = 3 if forced else None
        var result = vmap[_ball_parts](axis_size=size).vmap(out_axes=(1, 0, 1))(values)
        assert_equal(result[0].shape(), [3, 2])
        assert_equal(result[1].shape(), [2, 3])
        assert_equal(result[2].shape(), [3, 2])
        for i in range(2):
            for j in range(3):
                assert_true(result[0][j, i].same_representation(values[i, j]))
                assert_equal(result[1][i, j], Integer(i * 3 + j))
        assert_true(result[2].all())
        var tuple_result = vmap[_ball_tuple](in_axes=(0, None, 0), axis_size=size).vmap(in_axes=(0, None, 0))((values, Integer(7), marks))
        assert_equal(tuple_result[1].to_list(), [Integer(7) for _ in range(6)])
        assert_equal(tuple_result[2].to_list(), marks.to_list())
        for i in range(2):
            for j in range(3):
                assert_true(tuple_result[0][i, j].same_representation(values[i, j]))
    var empty = vmap[_ball_parts]().vmap(out_shape=([3], [3], [3]))(values.slice(0, stop=0))
    assert_equal(empty[0].shape(), [0, 3])
    assert_equal(empty[1].shape(), [0, 3])
    assert_equal(empty[2].shape(), [0, 3])


def _invert(flag: Bool) -> Bool:
    return not flag


def test_mask_elements_follow_nested_offsets_across_tiles() raises:
    var columns = vmap[_invert]().vmap(in_axes=-1)
    var bits = [i % 5 < 2 for i in range(51)]
    var result = columns(Mask(bits, shape=[3, 17]))
    assert_equal(result.shape(), [17, 3])
    for j in range(17):
        for i in range(3):
            assert_equal(result[j, i], not bits[i * 17 + j])
    assert_equal(columns(Mask().reshape([0, 17])).shape(), [17, 0])
    assert_equal(columns(Mask().reshape([3, 0])).shape(), [0, 3])
    with assert_raises(contains="A Bool argument maps a vector mask"):
        _ = vmap[_invert]()(Mask([True, False], shape=[1, 2]))


def _select_column(parts: Tuple[Mask, Bool]) raises -> Mask:
    return parts[0] if parts[1] else ~parts[0]


def test_tuple_mask_arguments_gather_strided_columns() raises:
    var bits = [i % 5 < 2 for i in range(27)]
    var matrix = Mask(bits, shape=[9, 3])
    var owners = matrix._storage.count()
    var select = vmap[_select_column](in_axes=(-1, 0))
    var result = select((matrix, Mask([True, False, True])))
    assert_equal(result.shape(), [3, 9])
    for i in range(9):
        assert_equal(result[0, i], bits[3 * i])
        assert_equal(result[1, i], not bits[3 * i + 1])
        assert_equal(result[2, i], bits[3 * i + 2])
    with assert_raises(contains="Mapped axes have different lengths"):
        _ = select((matrix, Mask([True])))
    assert_equal(matrix._storage.count(), owners)
    assert_equal(matrix.to_list(), bits)


def _shared_storage(a: Mask, b: Mask) -> Bool:
    return a._storage.ptr() == b._storage.ptr()


def test_unmapped_masks_reuse_storage() raises:
    var mask = Mask([True, False, True])
    var owners = mask._storage.count()
    var repeated = vmap[_shared_storage](in_axes=(None, None), axis_size=2)(mask, mask)
    assert_equal(repeated.to_list(), [True, True])
    assert_equal(mask._storage.count(), owners)


def _four(a: Integer, b: Integer, c: Integer, d: Integer) raises -> Integer:
    if a == d:
        raise Error("fourth argument matched")
    return a - b + c - d


def _four_context(
    a: Integer, b: Integer, c: Integer, d: Integer, *, context: Optional[ArithmeticContext] = None,
) raises -> Integer:
    return _four(a, b, c, d) if context else d


def _three_context(a: Integer, b: Integer, c: Integer, *, context: Optional[ArithmeticContext] = None) raises -> Integer:
    return a + b - c if context else c


def _two_context(a: Integer, b: Integer, *, context: Optional[ArithmeticContext] = None) -> Integer:
    return a if context else b


def _context_pair(a: Integer, *, context: Optional[ArithmeticContext] = None) -> Tuple[Integer, Bool]:
    return (a, Bool(context))


def _maybe(a: Integer, b: Integer) -> Optional[Integer]:
    if a > b:
        return a
    return None


def test_context_and_optional_adapters_preserve_argument_order() raises:
    var xs = Batch[Integer]([1, 2, 3])
    var ctx = ArithmeticContext()
    for forced in [False, True]:
        var size: Optional[Int] = 3 if forced else None
        var pair = vmap[_context_pair](axis_size=size)(xs[::-1], context=ctx)
        assert_equal(pair[0].to_list(), xs[::-1].to_list())
        assert_true(pair[1].all())
        assert_equal(vmap[_two_context](axis_size=size)(xs, 7, context=ctx).to_list(), xs.to_list())
        var three = vmap[_three_context](axis_size=size)(xs, 7, xs[::-1], context=ctx)
        assert_equal(three.to_list(), [Integer(5), Integer(7), Integer(9)])
        var maybe = vmap[_maybe](axis_size=size)(xs, 2)
        assert_equal(maybe[0].to_list(), [Integer(0), Integer(0), Integer(3)])
        assert_equal(maybe[1].to_list(), [False, False, True])
    var matrix = xs.reshape([1, 3])
    var four = vmap[_four_context]().vmap(in_axes=-1)
    assert_equal(four(matrix, 1, 3, 7)[2, 0], 7)
    assert_equal(four(matrix, 1, 3, 7, context=ctx)[2, 0], -2)
    assert_equal(four(matrix.slice(1, stop=0), 1, 3, 7, context=ctx).shape(), [0, 1])
    with assert_raises(contains="vmap failed at mapped index 1: vmap failed at mapped index 0: fourth argument matched"):
        _ = vmap[_four]().vmap(in_axes=-1)(matrix, 1, 3, 2)


comptime _Eight = Tuple[Integer, Bool, Integer, Bool, Integer, Bool, Integer, Bool]


def _reverse_pairs(x: _Eight) -> _Eight:
    return (x[6], x[7], x[4], x[5], x[2], x[3], x[0], x[1])


def _triple_sum(x: Tuple[Integer, Integer, Integer]) raises -> Integer:
    return x[0] + x[1] + x[2]


def test_tuple_inputs_and_outputs_at_arity_limits() raises:
    var xs = Batch[Integer]([1, 2, 3])
    var marks = Mask([True, False, False])
    var result = vmap[_reverse_pairs]()((xs, marks, xs, marks, xs, marks, xs[::-1], ~marks))
    assert_equal(result[0].to_list(), xs[::-1].to_list())
    assert_equal(result[1].to_list(), (~marks).to_list())
    assert_equal(result[6].to_list(), xs.to_list())
    assert_equal(result[7].to_list(), marks.to_list())
    for forced in [False, True]:
        var size: Optional[Int] = 3 if forced else None
        var total = vmap[_triple_sum](axis_size=size)((xs, xs[::-1], Integer(5)))
        assert_equal(total.to_list(), [Integer(9), Integer(9), Integer(9)])


def _row_pair(row: Batch[Integer]) raises -> Tuple[Batch[Integer], Mask]:
    return (row[::-1], row > 0)


def test_strided_batch_views_and_failure_finishing_second_field() raises:
    var matrix = Batch[Integer]([1, -2, 3, -4, 5, -6]).reshape([2, 3])
    var owners = matrix._owner.count()
    var result = vmap[_row_pair](in_axes=-1)(matrix)
    assert_equal(result[0].to_list(), [Integer(-4), Integer(1), Integer(5), Integer(-2), Integer(-6), Integer(3)])
    assert_equal(result[1].to_list(), [True, False, False, True, True, False])
    var empty = matrix.slice(0, stop=0)
    with assert_raises(contains="Empty mask mapping needs out_shape"):
        result = vmap[_row_pair](out_shape=([3], None))(empty)
    assert_equal(result[0].shape(), [3, 2])
    assert_equal(result[1].shape(), [3, 2])
    _ = empty^
    assert_equal(matrix._owner.count(), owners)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
