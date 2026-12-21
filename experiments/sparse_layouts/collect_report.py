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


def compare_clip(old, new):
    """Alternate driver order and compare medians across the Integer block boundary."""
    print("workers stored case old_us new_us faster_pairs")
    with (new / "clip_timings").open("w") as raw:
        for workers, cpus in [(1, os.getenv("CPU", "2")), (4, os.getenv("CPUS", "0-3"))]:
            for n in (64, 8192, 65535, 65536, 65537, 131072, 196608):
                runs = defaultdict(list)
                versions = [("old", old), ("new", new)]
                for trial in range(8):
                    for version, path in versions:
                        cmd = ["taskset", "-c", cpus, path / "time", str(workers), "22", "clip", str(n)]
                        samples = defaultdict(list)
                        for line in subprocess.check_output(cmd, text=True).splitlines():
                            case, count, sample, _, _, ns = line.split()
                            print(trial, version, workers, line, file=raw)
                            assert int(count) == n
                            if int(sample) >= 2:
                                samples[case].append(int(ns))
                        for case in ("clip", "mixed-clip"):
                            assert len(samples[case]) == 20
                            runs[case, version].append(median(samples[case]))
                    versions.reverse()
                for case in ("clip", "mixed-clip"):
                    a, b = runs[case, "old"], runs[case, "new"]
                    wins = sum(y < x for x, y in zip(a, b))
                    print(workers, n, case, round(median(a) / 1000, 2), round(median(b) / 1000, 2), wins)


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
        elif case in ("keep", "clip", "mixed-clip", "hyp2f1") and int(count) <= 4096:
            # The single retained block can keep the removed fill's slot.
            # Float and Integer sizes here are for the Linux x86-64 driver.
            width = 72 if case in ("keep", "hyp2f1") else 16
            assert new_live in (live, live + width), (case, count, live, new_live)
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
    if len(sys.argv) == 4 and sys.argv[3] == "--clip":
        compare_clip(Path(sys.argv[1]), Path(sys.argv[2]))
    else:
        compare(Path(sys.argv[1]), Path(sys.argv[2]))
