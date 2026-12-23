"""Time complete solves only if both execution paths give the same certificate."""

import argparse
import os
from pathlib import Path

from measure import run, sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cpus", required=True, type=int, nargs=4)
    args = parser.parse_args()
    if len(set(args.cpus)) != 4:
        parser.error("Choose four distinct CPUs")
    os.sched_setaffinity(0, args.cpus)
    proofs = {}

    def paired(binary, case, target_ns):
        proof, verdict, metrics = sample(binary, case, target_ns)
        name, _, bits = case
        if verdict[0] != "met" or proofs.setdefault((name, bits), proof) != proof:
            raise ValueError(f"Inconsistent or incomplete proof for {case}")
        return proof, verdict, metrics

    cases = [(name, method, bits) for name in ("exp", "erf")
             for bits in (80, 112, 155, 177, 202) for method in ("scalar", "mapped")]
    run(args.worker.resolve(), args.output, 11, 20, workloads=cases, sample_case=paired)


if __name__ == "__main__":
    main()
