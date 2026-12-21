"""Compare two collect.sh output directories on idle Linux CPUs."""

import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def allocations(directory):
    result = {}
    for line in (directory / "bytes").read_text().splitlines():
        case, count, sample, peak, live, _ = line.split()
        if int(sample):
            result[case, count] = (int(peak), int(live))
    return result


def compare(old, new):
    before, after = allocations(old), allocations(new)
    assert len(before) == 37 and before.keys() == after.keys()
    # Detect missing allocation hooks, including an ABI change that would
    # stop the profiler from seeing the main result buffers.
    for run in [before, after]:
        assert run["full", "131072"][1] >= 2 * 131072 * (72 + 8)
    times = defaultdict(list)
    with (new / "timings").open("w") as raw:
        for workers, cpus in [(1, os.getenv("CPU", "2")), (4, os.getenv("CPUS", "0-3"))]:
            for version, path in [("old", old), ("new", new), ("new", new), ("old", old)]:
                command = ["taskset", "-c", cpus, path / "time", str(workers), "10"]
                for line in subprocess.check_output(command, text=True).splitlines():
                    case, count, sample, _, _, ns = line.split()
                    print(version, workers, line, file=raw)
                    if int(sample) >= 2:
                        times[case, count, workers, version].append(int(ns))
    print("case count old_peak new_peak old_retained new_retained old_us_1 new_us_1 old_us_4 new_us_4")
    for case, count in before:
        peak, live = before[case, count]
        new_peak, new_live = after[case, count]
        if case.endswith("alignment"):
            # Broadcasts own the expanded index and two slot columns.
            # Identical coordinates can reuse the input positions.
            minimum = 24 * int(count) if case in ("alignment", "nested-alignment") else 8
            assert minimum <= new_live <= live, (case, count, live, new_live)
        else:
            assert live == new_live, (case, count, live, new_live)
        row = []
        for workers in (1, 4):
            for version in ("old", "new"):
                samples = times[case, count, workers, version]
                assert len(samples) == 16
                row.append(round(median(samples) / 1000, 2))
        print(case, count, peak, new_peak, live, new_live, *row)


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]))
