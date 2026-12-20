"""Run paired comparisons in both orders on up to four physical cores."""

import json
import os
from pathlib import Path
import resource
from statistics import median, quantiles
import subprocess
import sys
import time


COMPARISONS = (
    ("scalar", "scalar_pair"), ("scalar", "interleaved"), ("interleaved", "scalar_pair"),
    ("interleaved", "scalar_composed"), ("scalar_composed", "scalar_pair"),
    ("grouped", "alternating"), ("scalar_pair", "scalar_shared"), ("map_pair", "map_shared"),
    ("full_explicit", "full_shared"), ("full", "full_shared"),
    ("pack", "pack_pair"), ("map", "map_pair"), ("map_composed", "map_pair"),
    ("full_composed", "full_explicit"), ("full_explicit", "full_pair"),
    ("collect", "collect_pair"), ("collect_pair", "together"), ("together", "reserve"),
    ("collect_pair", "reserve"), ("full", "full_pair"), ("full_pair", "full_together"),
    ("full_together", "full_reserve"), ("full_pair", "full_reserve"),
)
CASES = ("0", "2", "64", "64-mixed", "1024", "4096", "64-prune", "4096-prune")


def sample(executable, order):
    start = time.monotonic()
    result = subprocess.check_output([executable, order], text=True)
    elapsed = time.monotonic() - start
    rows = {}
    for line in result.splitlines():
        name, *numbers = line.split()
        if name in ("bytes", "capacity"):
            continue
        if name == "case":
            count, retained, slots, mixed = map(int, numbers)
            case = str(count) if retained == 2 * count else f"{count}-prune"
            if mixed:
                case += "-mixed"
            assert slots == count + 1 and case not in rows
            assert retained == {"64-prune": 96, "4096-prune": 4096}.get(case, count * 2)
            rows[case] = {}
        else:
            n, ns = map(int, numbers)
            assert n > 0 and ns > 0 and name not in rows[case]
            rows[case][name] = ns / n
    assert tuple(rows) == CASES
    assert all(row.keys() == {k for comp in COMPARISONS for k in comp} for row in rows.values())
    return rows, elapsed


def report(runs):
    print("entries, reference, candidate, reference ns, candidate ns, paired delta ns, change %, Q1 %, Q3 %, core medians %")
    for case in CASES:
        for a, b in COMPARISONS:
            samples = [row[case] for core in runs.values() for row in core]
            changes = [100 * (r[b] / r[a] - 1) for r in samples]
            q1, change, q3 = quantiles(changes, n=4, method="inclusive")
            times = [median(r[k] for r in samples) for k in (a, b)]
            delta = median(r[b] - r[a] for r in samples)
            cores = [median(100 * (r[case][b] / r[case][a] - 1) for r in rows) for rows in runs.values()]
            print(case, a, b, *(f"{t:.1f}" for t in times), f"{delta:+.1f}",
                  *(f"{p:+.2f}" for p in (change, q1, q3, *cores)), sep=", ")


def cpu_seconds():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def main(executable):
    check = subprocess.check_output([executable, "check"], text=True)
    for line in check.splitlines():
        if line.startswith(("bytes ", "capacity ")):
            print(line, flush=True)
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        cores.setdefault((topology / "thread_siblings_list").read_text(), cpu)
    runs = {}
    for cpu in list(cores.values())[:4]:
        os.sched_setaffinity(0, {cpu})
        runs[cpu] = []
        wall = 0
        start = cpu_seconds()
        for i in range(11):
            for order in ("forward", "reverse"):
                rows, duration = sample(executable, order)
                wall += duration
                if i:
                    runs[cpu].append(rows)
        print("CPU", cpu, "samples", len(runs[cpu]), "CPU/wall", round((cpu_seconds() - start) / wall, 3),
              flush=True)
    report(runs)
    print("RAW", json.dumps(runs, separators=(",", ":")))


def combine(paths):
    """Pool observations from repeated runs of the same binary on the same cores."""
    runs = {}
    for path in paths:
        raw, = (line[4:] for line in Path(path).read_text().splitlines() if line.startswith("RAW "))
        data = json.loads(raw)
        if runs and data.keys() != runs.keys():
            raise ValueError("Inconsistent CPU sets across runs")
        for cpu, samples in data.items():
            runs.setdefault(cpu, []).extend(samples)
    report(runs)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--combine"] and len(sys.argv) >= 3:
        combine(sys.argv[2:])
    elif len(sys.argv) == 2 and sys.argv[1] != "--combine":
        main(Path(sys.argv[1]))
    else:
        sys.exit("usage: profile_pairs.py EXECUTABLE | --combine LOG ...")
