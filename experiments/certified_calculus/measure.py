"""Reproduce the Linux calculus comparison with one fresh worker per sample."""

import argparse
import csv
from fractions import Fraction as Q
from functools import cache
import math
import os
from pathlib import Path
import random
from statistics import median, quantiles
import subprocess
import time


ROOTS = ("sqrt2", "log2", "third")
INTEGRALS = ("exp", "fifth", "decay")
BUDGET = 65535
SEED = 20261222


def cases():
    for name in ROOTS:
        for bits in (32, 64, 80, 128, 256, 512):
            for method in ("bisect", "newton"):
                yield name, method, bits
            if name == "third":
                yield name, "fixed", bits
    for name in INTEGRALS:
        for bits in (8, 12, 24, 40, 56, 64, 80):
            if bits in (8, 12, 40):
                yield name, "range", bits
            yield name, "simpson", bits


@cache
def reference(name):
    """Narrow independent rational enclosures. sqrt(2) uses squaring instead."""
    if name == "third":
        return Q(1, 3), Q(1, 3)
    if name == "fifth":
        return Q(1, 6), Q(1, 6)
    # Integrate x**-2 and sqrt(x) on [1/256, 1].
    if name == "pole":
        return Q(255), Q(255)
    if name == "cut":
        return Q(1365, 2048), Q(1365, 2048)
    if name == "endpoint":
        return Q(2, 3), Q(2, 3)
    if name == "erf":
        # Integrate the alternating series on [0, 1]. Bound pi independently
        # with Machin's formula, then round both square roots outwards.
        def atan_inverse(q):
            lo = sum(Q((-1)**k, (2*k + 1) * q**(2*k + 1)) for k in range(84))
            return lo, lo + Q(1, 169 * q**169)

        a, b = atan_inverse(5)
        c, d = atan_inverse(239)
        lo, hi = 16*a - 4*d, 16*b - 4*c
        unit = 1 << 320
        lower = math.isqrt(lo.numerator * unit**2 // lo.denominator)
        upper = 1 + math.isqrt(hi.numerator * unit**2 // hi.denominator)
        s = sum(Q((-1)**k, math.factorial(k) * (2*k + 1) * (2*k + 2)) for k in range(80))
        err = Q(1, math.factorial(80) * 161 * 162)
        return 2*s*unit / upper, 2*(s + err)*unit / lower
    if name == "log2":
        # log(2) = 2 atanh(1/3). The remaining ratios are below 1/9.
        n = 220
        lo = sum(Q(2, (2*k + 1) * 3**(2*k + 1)) for k in range(n))
        return lo, lo + Q(9, 8) * Q(2, (2*n + 1) * 3**(2*n + 1))
    # The factorial series for e, then bound the tail by a geometric sum.
    n = 60
    lo = sum(Q(1, math.factorial(k)) for k in range(n + 1))
    hi = lo + Q(1, n * math.factorial(n))
    if name in ("exp", "complex", "refused", "delayed", "loose", "marginal", "vacuous",
                "late4", "late6", "late8"):
        return lo - 1, hi - 1
    if name == "scaled":
        return (lo - 1) * 2**32, (hi - 1) * 2**32
    if name == "decay":
        return 1 - 1 / lo**16, 1 - 1 / hi**16
    raise ValueError(name)


def check(case, witness, budget=BUDGET, *, monitor=False):
    name, _, goal = case
    status, calls, precision, left, right = witness
    lo, hi = Q(left), Q(right)
    calls, precision = int(calls), int(precision)
    if not (0 < calls <= budget and lo < hi and precision >= max(32, goal + 16)):
        raise ValueError((case, witness))
    if name == "sqrt2":
        valid = 1 <= lo and lo**2 < 2 < hi**2 and hi <= 2
    else:
        lower, upper = reference(name)
        valid = lo <= lower <= upper <= hi
    if not valid:
        raise ValueError(f"Failed reference check for {case}")
    error = (hi - lo) if name in ROOTS else (hi - lo) / 2
    # The root contract uses width. The integral contract uses radius.
    achieved = error.denominator.bit_length() - error.numerator.bit_length()
    if error > Q(2)**(-achieved):
        achieved -= 1
    if (status == "met") != (achieved >= goal):
        raise ValueError(f"Wrong goal status for {case}")
    if status == "plateau" and monitor and name not in ROOTS and calls < budget:
        return status, achieved, calls, precision
    if status != "met" and (name in ROOTS or status != "calls" or calls != budget):
        raise ValueError(f"Unexpected early termination for {case}")
    return status, achieved, calls, precision


def sample(binary, case, target_ns, *, budget=BUDGET, extra=()):
    name, method, bits = case
    proc = subprocess.run(
        [binary, name, method, str(bits), str(budget), str(target_ns), *extra],
        text=True, stdout=subprocess.PIPE, timeout=90, check=True,
    )
    metrics, proof = proc.stdout.strip().splitlines()
    number, elapsed, before, peak = map(int, metrics.split())
    if not (number > 0 and elapsed > 0 and peak >= before > 0):
        raise ValueError((case, metrics))
    monitored = method in ("monitor", "monitor_range", "ellipse_range", "finest_range",
                           "cost_range", "tight_first_range", "tight_cost_range", "guarded_range",
                           "deferred_range")
    verdict = check(case, proof.split(), budget, monitor=monitored)
    return proof, verdict, (number, elapsed, before, peak)


def run(binary, folder, repeats, target_ms, *, workloads=None, sample_case=sample):
    # Heat the core before randomizing the workload order in every round.
    start = time.monotonic()
    while time.monotonic() - start < 2:
        sample(binary, ("exp", "simpson", 56), 50000000)

    rng = random.Random(SEED)
    order = list(cases() if workloads is None else workloads)
    data = {case: [] for case in order}
    proofs = {}
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "samples.csv").open("w", newline="") as raw:
        writer = csv.writer(raw, lineterminator="\n")
        writer.writerow(("round", "case", "method", "goal", "solves", "elapsed_ns", "warm_kib", "peak_kib"))
        for i in range(repeats):
            rng.shuffle(order)
            for case in order:
                proof, verdict, metrics = sample_case(binary, case, target_ms * 1000000)
                if proofs.setdefault(case, (proof, verdict)) != (proof, verdict):
                    raise ValueError(f"Inconsistent certificate for {case}")
                data[case].append(metrics)
                writer.writerow((i + 1, *case, *metrics))
            raw.flush()
            print(f"Round {i + 1}/{repeats} verified {len(order)} certificates", flush=True)

    with (folder / "results.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(("case", "method", "goal", "stop", "achieved", "calls", "precision",
                         "median_us", "q1_us", "q3_us", "median_peak_kib", "median_growth_kib"))
        for case, values in data.items():
            times = [elapsed / n / 1000 for n, elapsed, _, _ in values]
            q1, mid, q3 = quantiles(times, n=4, method="inclusive")
            writer.writerow((*case, *proofs[case][1], round(mid, 3), round(q1, 3), round(q3, 3),
                             median(peak for _, _, _, peak in values),
                             median(peak - base for _, _, base, peak in values)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, default=Path("build/measure"))
    parser.add_argument("--output", type=Path, default=Path("build/calculus"))
    parser.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)))
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--target-ms", type=int, default=20)
    args = parser.parse_args()
    if args.repeats < 3 or args.target_ms <= 0:
        parser.error("Choose at least three repeats and a positive sample target.")
    os.sched_setaffinity(0, {args.cpu})
    run(args.worker.resolve(), args.output, args.repeats, args.target_ms)


if __name__ == "__main__":
    main()
