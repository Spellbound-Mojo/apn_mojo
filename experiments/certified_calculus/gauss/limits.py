"""Isolate the truncation and stored precision limits with exact witnesses."""

import argparse
import csv
from pathlib import Path
import subprocess

from measure import check


BUDGET = 1023
GOALS = {
    "exp": (80, 104, 105, 106, 107, 112, 120, 122, 123, 124, 128, 144, 153, 154, 155),
    "pole": (80, 86, 88, 89, 90, 91, 92, 96, 112, 120, 128, 136, 144),
    "cut": (80, 96, 104, 105, 106, 107, 108, 120, 124, 128, 144, 154),
}


def sweep(folder):
    for order in (28, 40):
        for bits in (128, 192):
            binary = folder / f"limits_{order}_{bits}"
            for name, goals in GOALS.items():
                lines = subprocess.check_output(
                    [binary, name, str(BUDGET), *map(str, goals)], text=True, timeout=90,
                ).splitlines()
                if len(lines) != 3 * len(goals):
                    raise ValueError(f"Incomplete output from {binary}")
                for i, goal in enumerate(goals):
                    meta, a, b = lines[3*i:3*i+3]
                    n, width, requested, tries, ok, plain_tries, plain_ok = map(int, meta.split())
                    if (n, width, requested) != (order, bits, goal):
                        raise ValueError(f"Wrong table or goal in {meta}")
                    for method, proof, probes, accepted in (
                        ("adaptive", a, tries, ok), ("gauss_range", b, plain_tries, plain_ok),
                    ):
                        status, achieved, calls, precision = check((name, method, goal), proof.split(), BUDGET)
                        if not (0 <= accepted <= probes and probes + 4 * accepted <= calls):
                            raise ValueError(f"Inconsistent panel counts in {meta}")
                        yield (name, method, goal, order, bits, BUDGET, status, achieved,
                               calls, precision, probes, accepted)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    rows = list(sweep(folder))
    with (folder / "limits.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(("case", "method", "goal", "max_order", "table_bits", "budget",
                         "stop", "achieved", "calls", "precision", "probes", "gauss_bounds"))
        writer.writerows(rows)
    print(f"Verified {len(rows)} table and fallback witnesses")
