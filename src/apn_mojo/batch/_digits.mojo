"""Decimal digit texts converted on the worker pool, for batch JSON reads."""

from ._parallel import _map_values
from ._values import _Values
from ..integer.value import Integer
from ..common.conversion import _ConversionBudget


def _digits_at(texts: List[String], index: Int) raises -> Integer:
    ref text = texts[index]
    if not text:
        return Integer(0)
    var budget = _ConversionBudget(None)
    return Integer._parse_json_digits(text, budget, index)


def _parse_digit_texts(texts: List[String], diagnostic: String = "") raises -> _Values[Integer]:
    """Each validated canonical decimal text as an Integer, an empty text as
    zero; long runs convert on the worker pool. For readers whose budget does
    not count allocations: the conversions charge nothing."""
    return _map_values[_digits_at](texts, len(texts), diagnostic=diagnostic)
