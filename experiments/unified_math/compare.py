"""Compare alternating optimized binaries on one available logical CPU (Linux)."""

import json
import os
import statistics
import subprocess
import sys

WORKLOADS = (
    "sin scalar zero", "sin scalar", "sin one zero", "sin rank zero",
    "sin 64", "sin transposed 4x4x4", "sin_cos 64",
    "add scalar to 4096", "add row to 128x32", "add scalar integers",
    "sin sparse constant", "sin sparse 2", "sin sparse 64", "sin fully stored 64",
    "sin(exp) sparse 2",
)


def compare(a, b, pairs=60):
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    records = []
    for pair in range(pairs + 4):
        sample = {}
        for exe in ((a, b) if pair % 2 == 0 else (b, a)):
            data = subprocess.check_output([exe], text=True)
            *times, checksum = map(int, data.split())
            assert len(times) == len(WORKLOADS) and checksum == 16200256330 + 5000 + 2000 + 2 * 32 * 64 + 800, data
            sample[exe] = times
        if pair >= 4:
            records.append((sample[a], sample[b]))
    print("CPU", os.sched_getaffinity(0), "pairs", pairs, "checksum", checksum)
    print("Operation, median A ns, median B ns, change %, paired median %, paired IQR %")
    for i, op in enumerate(WORKLOADS):
        x = statistics.median(u[i] for u, _ in records)
        y = statistics.median(v[i] for _, v in records)
        q1, med, q3 = statistics.quantiles([100 * (v[i] / u[i] - 1) for u, v in records])
        print(f"{op}, {x:.1f}, {y:.1f}, {100 * (y / x - 1):+.2f}, {med:+.2f}, [{q1:+.2f}, {q3:+.2f}]")
    print("RAW", json.dumps(records, separators=(",", ":")))


if __name__ == "__main__":
    compare(*sys.argv[1:])
