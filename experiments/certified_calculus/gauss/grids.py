"""Measure the accuracy, promotions, runtime and size of three Gauss table builds."""

import argparse
import csv
import os
from pathlib import Path
import subprocess

from limits import inspect
from measure import run, sample


GRIDS = {"pair": (128, 192), "wide": (128, 256), "triple": (128, 192, 256)}
BUDGET = 4095
COMMON = (80, 96, 112, 113, 128, 144, 155, 156, 160, 176, 177, 180,
          187, 188, 189, 192, 200, 208, 216, 224, 230, 232, 233, 236)
EXTRA = {
    "exp": (153, 154, 159),
    "scaled": (64, 121, 123, 127, 129, 152, 157, 198, 199, 201),
    "pole": (111, 140, 152, 181),
    "cut": (154, 190),
}
TIMED = {
    "exp": (80, 112, 113, 128, 155, 176, 177, 192),
    "scaled": (80, 96, 112, 123, 128, 192),
    "pole": (80, 112, 128, 152, 192),
    "cut": (80, 128, 155, 192),
}


def limits(folder):
    for name, extra in EXTRA.items():
        goals = sorted(COMMON + extra)
        workers = [inspect(folder / grid / "limits", name, goals, budget=BUDGET,
                           patience=2, selection="expand") for grid in GRIDS]
        for group in zip(*workers, strict=True):
            base, base_proof, _ = group[0]
            for (grid, widths), (row, proof, counts) in zip(GRIDS.items(), group, strict=True):
                if row[:4] != base[:4] or row[3] != 40 or row[5] != BUDGET:
                    raise ValueError(f"Mismatched build for {row}")
                start = next((w for w in widths if w >= row[2] + 16), widths[-1])
                end = row[4]
                moves = counts.promotions
                if end not in widths or not 0 <= moves <= widths.index(end) - widths.index(start):
                    raise ValueError(f"Invalid promotion count for {row}")
                if (end != start) != (moves > 0):
                    raise ValueError(f"Grid change without matching count for {row}")
                if row[6] == "gap" or (base[6] == "met" and row[6] != "met"):
                    raise ValueError(f"Lost enclosure or previously reached goal for {row}")
                yield (*row[:3], grid, BUDGET, start, end, moves, *row[6:10],
                       row[10] + counts.previews, counts.upgrades, int(proof == base_proof))


def sizes(folder):
    for grid in GRIDS:
        directory = folder / grid
        source = (directory / "_gauss_table.mojo").stat().st_size
        for name in ("panels", "limits"):
            worker = directory / name
            listing = subprocess.check_output(["size", "-A", worker], text=True)
            sections = {s[0]: int(s[1]) for line in listing.splitlines()
                        if len(s := line.split()) == 3 and s[0].startswith(".")}
            yield grid, name, source, worker.stat().st_size, sections[".text"], sections[".rodata"]


def grid_sample(binary, case, target_ns):
    name, method, goal = case
    grid, _, mode = method.partition("_")
    worker = binary.parents[1] / grid / "panels"
    rule = "finest_range" if mode == "finest" else "ellipse_range"
    return sample(worker, (name, rule, goal), target_ns, budget=BUDGET)


def timings(folder, output, rows):
    # Include a control starting on the final grid when a promotion ends
    # at the finest width. A mixed-grid solve can have different endpoints.
    cases = []
    expected = {}
    for name, method, goal, grid, _, _, end, moves, *metrics in rows:
        if method != "gauss_range" or goal not in TIMED[name]:
            continue
        case = (name, grid, goal)
        cases.append(case)
        expected[case] = tuple(map(str, metrics[:4]))
        if moves and end == GRIDS[grid][-1]:
            cases.append((name, grid + "_finest", goal))
    run(folder / "pair" / "panels", output, 21, 20, workloads=cases, sample_case=grid_sample)
    with (output / "results.csv").open() as stream:
        for r in csv.DictReader(stream):
            key = (r["case"], r["method"], int(r["goal"]))
            actual = tuple(r[k] for k in ("stop", "achieved", "calls", "precision"))
            if key in expected and actual != expected[key]:
                raise ValueError(f"Timing result disagrees with accuracy sweep for {key}")
            if key[1].endswith("_finest"):
                normal = expected[key[0], key[1].removesuffix("_finest"), key[2]]
                if actual != normal:
                    print("Promotion changed the result", key, normal, actual)


def write(path, header, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    os.sched_setaffinity(0, {args.cpu})
    base = args.folder.resolve()
    rows = list(limits(base))
    write(base / "grids.csv", ("case", "method", "goal", "grid", "budget", "initial_bits",
                               "final_bits", "promotions", "stop", "achieved", "calls", "precision",
                               "certificates", "upgrades", "matches_pair"), rows)
    write(base / "grid_sizes.csv", ("grid", "worker", "source_bytes", "file_bytes",
                                    "text_bytes", "rodata_bytes"), sizes(base))
    for grid in GRIDS:
        results = [r for r in rows if r[3] == grid]
        print(grid, len(results), "checked,", sum(r[8] == "met" for r in results), "met", flush=True)
    if not args.check_only:
        timings(base, args.output or base / "grids", rows)
