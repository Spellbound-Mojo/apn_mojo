"""Compare add.mojo executables on idle Linux CPUs, rotating their order."""

import argparse
import os
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import median


def compare(programs, stored):
    print("workers case", *(program.name for program in programs))
    for workers, cpus in [(1, os.getenv("CPU", "2")), (4, os.getenv("CPUS", "0-3"))]:
        samples = defaultdict(list)
        for order in (programs, programs[::-1]):
            for i in range(len(order)):
                for program in order[i:] + order[:i]:
                    cmd = ["taskset", "-c", cpus, program, str(workers), "22", str(stored)]
                    for line in subprocess.check_output(cmd, text=True).splitlines():
                        case, index, ns = line.split()
                        if int(index) >= 2:
                            samples[case, program].append(int(ns))
        for case in ("equal", "independent", "near", "disjoint"):
            row = []
            for program in programs:
                times = samples[case, program]
                assert len(times) == 40 * len(programs)
                row.append(round(median(times) / 1_000_000, 3))
            print(workers, case, *row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stored", type=int, default=65536, help="Stored positions per operand")
    parser.add_argument("programs", nargs="+", type=Path)
    args = parser.parse_args()
    paths = [path.resolve() for path in args.programs]
    if len(set(paths)) != len(paths) or len(paths) < 2:
        raise SystemExit("Pass at least two distinct add.mojo executables.")
    compare(paths, args.stored)
