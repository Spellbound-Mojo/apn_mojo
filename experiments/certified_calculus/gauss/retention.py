"""Compare strict order screening and guarded retention at equal call budgets."""

import argparse
import csv
from pathlib import Path

from limits import inspect


GOALS = {
    "exp": (153, 154, 155, 192),
    "scaled": (121, 122, 123),
    "pole": (136, 140, 144, 152),
    "cut": (154, 155, 156),
    "loose": (44, 48, 56),
    "marginal": (16, 24, 40),
    "vacuous": (40,),
}
BUDGETS = {
    "pilot": (5, 40, 41, 42, 44, 45, 64, 96, 128, 256, 384, 512, 1023),
    "additional": (79, 81, 127, 159, 191, 223, 320, 401, 480, 640, 768, 1536, 4095),
    "full": (65535,),
}


def compare(binary, budgets):
    for name, targets in GOALS.items():
        for budget in budgets:
            strict = inspect(binary, name, targets, budget=budget)
            guarded = inspect(binary, name, targets, budget=budget, keep=True)
            for before, after in zip(strict, guarded, strict=True):
                a, x, _ = before
                b, y, stats = after
                if a[:4] != b[:4] or a[5] != b[5] or a[3] != 40:
                    raise ValueError("Mismatched comparison")
                if a[6] == "met" and b[6] != "met" or a[6] != "gap" and b[6] == "gap":
                    raise ValueError(f"Lost a completed goal or cover for {a}")
                yield (*a[:3], budget, *a[6:9], *b[6:9], stats.retained, int(x == y))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = []
    for group, budgets in BUDGETS.items():
        pairs = list(compare(args.binary, budgets))
        print(group, len(pairs), "pairs, goals met",
              sum(r[4] == "met" for r in pairs), "->", sum(r[7] == "met" for r in pairs), flush=True)
        rows.extend((*pair, group) for pair in pairs)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("case", "method", "goal", "budget", "strict_stop", "strict_bits",
                         "strict_calls", "guarded_stop", "guarded_bits", "guarded_calls",
                         "retained", "same_witness", "group"))
        writer.writerows(rows)
    print(f"Checked {len(rows)} pairs")
