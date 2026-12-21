"""Time three programs in every order on each of two physical cores."""

import itertools
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path


WORK = (
    "scalar", "one zero", "rank zero", "one nonzero", "sparse two", "sparse chain",
    "pair dense one zero", "pair dense 64", "pair sparse constant", "pair sparse two", "pair sparse 64",
)
VARIANTS = ("original", "explicit", "unified")


def inspect(folder):
    """Compare the exact text and the move calls in the dense timing loop."""
    for variant in VARIANTS:
        exe = folder / variant
        symbols = subprocess.check_output(["nm", "-nS", exe], text=True)
        entry, = [line for line in symbols.splitlines() if " t measure::time_dense(" in line]
        start, size, *_ = entry.split()
        start, size = int(start, 16), int(size, 16)
        assembly = subprocess.check_output([
            "objdump", "-d", "--no-show-raw-insn", f"--start-address={start}",
            f"--stop-address={start + size}", exe,
        ], text=True)
        moves = sum("call" in line and "::Batch::__init__(move:" in line for line in assembly.splitlines())
        print(variant, "dense loop bytes", size, "Batch move call sites", moves)
    explicit = (folder / "explicit.text").read_bytes()
    unified = (folder / "unified.text").read_bytes()
    print("Identical explicit and unified .text sections", explicit == unified, flush=True)


def sample(folder, cpu, rounds=10):
    os.sched_setaffinity(0, {cpu})
    records = []
    for i in range(rounds + 1):
        for order in itertools.permutations(VARIANTS):
            group = {}
            for variant in order:
                result = subprocess.check_output([folder / variant], text=True)
                times = list(map(int, result.split()))
                assert len(times) == len(WORK) and min(times) > 0, result
                group[variant] = times
            if i:
                records.append([group[key] for key in VARIANTS])
    print("CPU", cpu, "triples", len(records), flush=True)
    return records


def report(records):
    print("Workload, original ns, explicit ns, unified ns, E/O %, U/E %, U/O %")
    for i, name in enumerate(WORK):
        times = [statistics.median(row[k][i] for row in records) for k in range(3)]
        changes = [100 * (statistics.median(row[b][i] / row[a][i] for row in records) - 1)
                   for a, b in ((0, 1), (1, 2), (0, 2))]
        print(name, *(f"{v:.1f}" for v in times), *(f"{v:+.2f}" for v in changes), sep=", ")


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    inspect(folder)
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        cores.setdefault((topology / "thread_siblings_list").read_text(), cpu)
    runs = [sample(folder, cpu) for cpu in list(cores.values())[:2]]
    report(list(itertools.chain.from_iterable(runs)))
    print("RAW", json.dumps(runs, separators=(",", ":")))
