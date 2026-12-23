"""Attribute live integration storage by releasing the two owners in both orders."""

from std.ffi import external_call
from std.sys import argv, size_of
from std.testing import assert_equal
from apn_mojo import Ball, Rational
from apn_mojo.calculus import IntegralResult, integrate
from apn_mojo.calculus._evaluation import _Work
from apn_mojo.calculus.integration import _Panel, _RealRule, _Samples, _initial_cover, _split
from measure import Callback, Outcome, _decay, _decay_fourth, _missing, _scattered
from probe import _exponential, _fifth, _fourth_of_fifth


@no_inline
def _release[T: Movable & Deinitable](var owner: T):
    _ = owner^


def _replay[f: Callback, d: Callback, smooth: Bool](
    goal: Int, budget: Int, result: IntegralResult, tree_first: Bool,
) raises:
    var work = _Work(goal, budget, None)
    if work.bits != result.precision() or not result.enclosure():
        raise Error("This probe requires one precision and a complete integral.")
    var expected = result.enclosure().value()
    var lo = Rational(0)
    var hi = Rational(1)
    external_call["profile_begin", NoneType]()
    var samples = _Samples()
    var rule = _RealRule[f, d, smooth]()
    var nodes = _initial_cover(lo, hi, rule, samples, work)
    # Follow the package's actual split path to the public stopping point.
    while work.calls < result.evaluations():
        _split(nodes, rule, samples, work)
    var count = len(nodes)
    var reserved = nodes.capacity() * size_of[_Panel]()
    var points = 0
    for i in range(len(samples.pages)):
        points += len(samples.pages[i].values)
    var peak = external_call["profile_peak", Int]()
    var live = external_call["profile_live", Int]()
    assert_equal(work.calls, result.evaluations())
    assert_equal(nodes[0].area.lower_rational(), expected.lower_rational())
    assert_equal(nodes[0].area.upper_rational(), expected.upper_rational())
    assert_equal(external_call["profile_live", Int](), live)
    var remaining: Int
    if tree_first:
        _release(nodes^)
        remaining = external_call["profile_live", Int]()
        _release(samples^)
    else:
        _release(samples^)
        remaining = external_call["profile_live", Int]()
        _release(nodes^)
    var rest = external_call["profile_end", Int]()
    assert_equal(rest, 0)
    print(count, reserved, points, peak, live, remaining)


def _profile[f: Callback, d: Callback, smooth: Bool](goal: Int, budget: Int) raises:
    var result: IntegralResult
    comptime if smooth:
        result = integrate[f, d](0, 1, abs_bits=goal, max_evaluations=budget)
    else:
        result = integrate[f](0, 1, abs_bits=goal, max_evaluations=budget)
    _replay[f, d, smooth](goal, budget, result, True)
    _replay[f, d, smooth](goal, budget, result, False)
    Outcome.integral(result^).report()


def _run[f: Callback, d: Callback](smooth: Bool, goal: Int, budget: Int) raises:
    if smooth:
        _profile[f, d, True](goal, budget)
    else:
        _profile[f, f, False](goal, budget)


def main() raises:
    var args = argv()
    if len(args) != 5:
        raise Error("Pass workload, rule, goal bits and call budget.")
    var smooth = args[2] == "simpson"
    var goal = Int(args[3])
    var budget = Int(args[4])
    if args[1] == "exp" and args[2] == "fallback":
        _profile[_exponential, _missing, True](goal, budget)
    elif args[1] == "exp" and args[2] == "few":
        _profile[_exponential, _scattered[17], True](goal, budget)
    elif args[1] == "exp" and args[2] == "rare":
        _profile[_exponential, _scattered[257], True](goal, budget)
    elif not smooth and args[2] != "range":
        raise Error("Unknown integration rule.")
    elif args[1] == "exp":
        _run[_exponential, _exponential](smooth, goal, budget)
    elif args[1] == "fifth":
        _run[_fifth, _fourth_of_fifth](smooth, goal, budget)
    elif args[1] == "decay":
        _run[_decay, _decay_fourth](smooth, goal, budget)
    else:
        raise Error("Unknown workload.")
