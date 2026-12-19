"""Typed recovery at public conversion and shape boundaries."""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true
from apn_mojo import (
    Batch, Integer, Float, ConversionLimits, ConversionError, ConversionLimitError,
    ShapeError, ShapeErrorKind, shape_size, broadcast_shape,
)


def _failure[T: Movable & Deinitable](
    limits: ConversionLimits, operation: Some[def(ConversionLimits) raises -> T]
) raises -> ConversionError:
    try:
        _ = limits.convert[T](operation)
    except failure:
        comptime assert type_of(failure) == ConversionError
        return failure^
    raise Error("Expected a conversion failure")


def _limit(error: ConversionError) raises -> ConversionLimitError:
    guard case .some(limit) = error.limit else:
        raise error.cause
    return limit


def test_text_recovery_and_fresh_limits() raises:
    var limits = ConversionLimits(max_input_bytes=3, max_digits=2)

    def parse(b: ConversionLimits) raises -> Integer:
        return Integer.parse("123", limits=b)

    var limit = _limit(_failure[Integer](limits, parse))
    assert_equal(String(limit.name), "max_digits")
    assert_equal(limit.requested, 3)
    assert_equal(limit.allowed, 2)
    assert_true(not limit.element)
    var malformed = _failure[Integer](
        limits, lambda (b: ConversionLimits) raises -> Integer: Integer("1x", limits=b)
    )
    assert_true(not malformed.limit)
    assert_true("invalid digit at byte 1" in String(malformed.cause))
    var input = _limit(_failure[Integer](
        limits, lambda (b: ConversionLimits) raises -> Integer: Integer("1234", limits=b)
    ))
    assert_equal(String(input.name), "max_input_bytes")
    assert_equal(input.requested, 4)
    assert_equal(input.allowed, 3)
    var value = limits.convert[Integer](
        lambda (b: ConversionLimits) raises -> Integer: Integer("12", limits=b)
    )
    assert_equal(value, 12)
    var output = _limit(_failure[String](
        ConversionLimits(max_output_bytes=1),
        lambda (b: ConversionLimits) raises {value} -> String: value.to_string(limits=b),
    ))
    assert_equal(String(output.name), "max_output_bytes")
    assert_equal(output.requested, 2)
    var allocation = _limit(_failure[Float](
        ConversionLimits(max_allocated_bytes=0),
        lambda (b: ConversionLimits) raises -> Float: Float("12345678901234567890.125", limits=b),
    ))
    assert_equal(String(allocation.name), "max_allocated_bytes")
    assert_true(allocation.requested > allocation.allowed)


def test_batch_coordinates_and_atomicity() raises:
    var limits = ConversionLimits(max_digits=2)
    var original = Batch[Integer]([1, 23]).reshape([1, 2])
    var text = original.to_json()
    var destination = Batch[Integer]([17])
    var failed = False
    try:
        destination = limits.convert[Batch[Integer]](
            lambda (b: ConversionLimits) raises {text} -> Batch[Integer]: Batch[Integer].from_json(text, limits=b)
        )
    except failure:
        failed = True
        var limit = _limit(failure)
        assert_equal(limit.element.or_else(-1), 1)
        assert_equal(limit.requested, 3)
        assert_true("at logical element 1 (zero-based)" in String(failure))
    assert_true(failed)
    assert_equal(destination.to_json(), Batch[Integer]([17]).to_json())
    var invalid = text.replace('"23"', '"x"')
    var malformed = _failure[Batch[Integer]](
        limits,
        lambda (b: ConversionLimits) raises {invalid} -> Batch[Integer]: Batch[Integer].from_json(invalid, limits=b),
    )
    assert_true(not malformed.limit)
    assert_equal(malformed.element.or_else(-1), 1)
    assert_equal(malformed.offset.or_else(-1), invalid.byte_length() - 2)
    assert_true("noncanonical integer" in String(malformed))
    var values = _limit(_failure[String](
        ConversionLimits(max_values=1),
        lambda (b: ConversionLimits) raises {original} -> String: original.to_json(limits=b),
    ))
    assert_equal(String(values.name), "max_values")
    assert_equal(values.requested, 2)
    assert_equal(values.element.or_else(-1), 1)
    try:
        _ = Batch[Integer].from_json(text, limits=limits)
    except broad:
        comptime assert type_of(broad) == Error
        assert_true("max_digits limit 2" in String(broad))
        return
    raise Error("Expected a plain Error at the original entry point")


def test_wrapped_float_record_keeps_cause_and_limit() raises:
    var text = Batch[Float]([Float.zero(), Float(1)]).to_json()

    def read(b: ConversionLimits) raises {text} -> Batch[Float]:
        return Batch[Float].from_json(text, limits=b)

    var failure = _failure[Batch[Float]](ConversionLimits(max_digits=0), read)
    var limit = _limit(failure)
    assert_equal(limit.element.or_else(-1), 1)
    assert_equal(limit.requested, 1)
    assert_true("Cannot read float interchange element 1" in String(failure.cause))
    assert_equal(String(failure), String(failure.cause))


def _bad_size(shape: List[Int], expected: Int) raises -> ShapeError:
    try:
        _ = shape_size(shape, expected=expected)
    except failure:
        return failure^
    raise Error("Expected an invalid shape")


def test_shape_preflight_matches_layout() raises:
    assert_equal(shape_size([]), 1)
    assert_equal(shape_size([Int.max, 0, Int.max]), 0)
    var negative = _bad_size([0, -3], 0)
    assert_true(negative.kind == ShapeErrorKind.negative_dimension)
    assert_equal(negative.axis.or_else(-1), 1)
    assert_equal(negative.actual, -3)
    var overflow = _bad_size([Int.max, 2], 0)
    assert_true(overflow.kind == ShapeErrorKind.overflow)
    assert_equal(overflow.axis.or_else(-1), 0)
    assert_equal(overflow.expected, Int.max // 2)
    var batch = Batch[Integer]([1, 2, 3])
    var mismatch = _bad_size([2, 2], len(batch))
    assert_true(mismatch.kind == ShapeErrorKind.size_mismatch)
    assert_true(not mismatch.axis)
    assert_equal(mismatch.actual, 4)
    assert_equal(mismatch.expected, 3)
    with assert_raises(contains="Cannot reshape to a different size"):
        batch = batch.reshape([2, 2])
    assert_equal(batch.shape(), List[Int](length=1, fill=3))
    var expected: List[Int] = [2, 0, 3]
    assert_equal(broadcast_shape([2, 1, 3], [0, 1]), expected)
    try:
        _ = broadcast_shape([2, 3], [4])
    except failure:
        comptime assert type_of(failure) == ShapeError
        assert_true(failure.kind == ShapeErrorKind.incompatible)
        assert_equal(failure.axis.or_else(-1), 1)
        assert_equal(failure.actual, 3)
        assert_equal(failure.expected, 4)
        return
    raise Error("Expected incompatible axes")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
