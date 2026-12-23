"""Report exact witnesses and probe counts for a generated table."""

from std.sys import argv
from apn_mojo import BallContext, ComplexBall, Rational
from cases import _inverse_fourth, _inverse_limit, _inverse_square, _sqrt, _sqrt_box, _sqrt_fourth
from measure import Callback
from panels import _complex_exp, _delayed, _inflated, _scaled, _trial
from probe import _exponential
from rule import Adaptive, Certificate, RangeAdaptive, Selection
from worker import _exp_limit
import _gauss_table as table


def _late[depth: Int](z: ComplexBall, /, *, context: BallContext) raises -> Optional[Rational]:
    # Both bounds are valid. Only a narrow strip gets the tighter proof.
    if z.imag().upper_rational() > Rational(1, 1 << depth):
        return _inflated[48](z, context=context)
    return _exp_limit(z, context=context)


def _compare[f: Callback, d: Callback, certify: Certificate](
    lo: Rational, goal: Int, budget: Int, keep: Bool, patience: Int, lookahead: Bool, selection: Selection,
) raises:
    var smooth = Adaptive[f, d, certify](
        goal, keep_wider=keep, patience=patience, lookahead=lookahead, selection=selection,
    )
    var plain = RangeAdaptive[f, certify](
        goal, keep_wider=keep, patience=patience, lookahead=lookahead, selection=selection,
    )
    var a = _trial(smooth, lo, 1, goal, budget, patience > 0)
    var b = _trial(plain, lo, 1, goal, budget, patience > 0)
    print(
        table.last, goal, smooth.cell_bits, smooth.attempts, smooth.accepted, smooth.retained,
        plain.cell_bits, plain.attempts, plain.accepted, plain.retained,
        smooth.previews, plain.previews, smooth.expansions, plain.expansions, smooth.upgrades, plain.upgrades,
        smooth.promotions, plain.promotions,
    )
    a.report(allow_gap=True)
    b.report(allow_gap=True)


def main() raises:
    var args = argv()
    if len(args) < 4:
        raise Error("Pass integrand, budget and one or more goals.")
    var budget = Int(args[2])
    var lookahead = args[len(args) - 2] != "--blind"
    var option = args[len(args) - 2]
    var selection = Selection.fixed
    if option == "--expand":
        selection = .first
    elif option == "--cost":
        selection = .cost
    elif option == "--tight-first":
        selection = .tight_first
    elif option == "--tight-cost":
        selection = .tight_cost
    elif option == "--guarded":
        selection = .guarded
    var monitor = selection != Selection.fixed or not lookahead or option == "--monitor"
    var patience = Int(args[len(args) - 1]) if monitor else 0
    var keep = monitor or args[len(args) - 1] == "--retain"
    var end = len(args) - Int(keep) - Int(monitor)
    if end <= 3 or (monitor and patience < 1):
        raise Error("Expected goals and a positive patience for --monitor.")
    for i in range(3, end):
        var goal = Int(args[i])
        if args[1] == "exp":
            _compare[_exponential, _exponential, _exp_limit](0, goal, budget, keep, patience, lookahead, selection)
        elif args[1] == "complex":
            _compare[_exponential, _exponential, _complex_exp[False]](0, goal, budget, keep, patience, lookahead, selection)
        elif args[1] == "scaled":
            _compare[_scaled, _scaled, _inflated[32]](0, goal, budget, keep, patience, lookahead, selection)
        elif args[1] == "loose":
            _compare[_exponential, _exponential, _inflated[110]](0, goal, budget, keep, patience, lookahead, selection)
        elif args[1] == "marginal":
            _compare[_exponential, _exponential, _inflated[139]](0, goal, budget, keep, patience, lookahead, selection)
        elif args[1] == "vacuous":
            _compare[_exponential, _exponential, _inflated[200]](0, goal, budget, keep, patience, lookahead, selection)
        elif args[1] == "delayed":
            _compare[_exponential, _exponential, _delayed](0, goal, budget, keep, patience, lookahead, selection)
        elif args[1] == "late4":
            _compare[_exponential, _exponential, _late[4]](0, goal, budget, keep, patience, lookahead, selection)
        elif args[1] == "late6":
            _compare[_exponential, _exponential, _late[6]](0, goal, budget, keep, patience, lookahead, selection)
        elif args[1] == "late8":
            _compare[_exponential, _exponential, _late[8]](0, goal, budget, keep, patience, lookahead, selection)
        elif args[1] == "pole":
            _compare[_inverse_square, _inverse_fourth, _inverse_limit](Rational(1, 256), goal, budget, keep, patience, lookahead, selection)
        elif args[1] == "cut":
            _compare[_sqrt, _sqrt_fourth, _sqrt_box](Rational(1, 256), goal, budget, keep, patience, lookahead, selection)
        else:
            raise Error("Unknown workload.")
