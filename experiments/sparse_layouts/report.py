"""Summarize the pinned single-thread Mojo samples. All times are medians."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys


def load(path):
    groups = defaultdict(list)
    for line in Path(path).read_text().splitlines():
        kind, *fields = line.split()
        sample, *fields = map(int, fields)
        if kind not in {"public", "index", "lookup", "views"}:
            raise ValueError(f"unrecognized measurement: {line}")
        if sample == 0:
            continue
        key = (kind, *fields[:4])
        groups[key].append(fields[4:])
    for key, rows in groups.items():
        assert len(rows) == 7, (key, len(rows))
        yield key, [median(column) for column in zip(*rows)]


def report(path):
    data = dict(load(path))
    assert sum(k[0] == "public" for k in data) == 22
    assert sum(k[0] == "index" for k in data) == 72
    if any(k[0] == "lookup" for k in data):
        assert sum(k[0] == "lookup" for k in data) == 22
        assert sum(k[0] == "views" for k in data) == 18
    print("rank cols pattern stored | dense/sparse pairs: capacity KiB | build us | lookup ns | sum us")
    for (kind, rank, cols, pattern, stored), row in data.items():
        if kind == "public":
            print(rank, cols, pattern, stored, *(round(x / scale, 2) for x, scale in zip(
                row, (1024, 1024, 1000, 1000, 8192, 8192, 1000, 1000)
            )))
    if any(k[0] == "lookup" for k in data):
        print("rank cols pattern stored | bitmap KiB | add us | ns/query | reshape, row, transpose, transposed sum us")
    for (kind, rank, cols, pattern, stored), row in data.items():
        if kind == "lookup":
            views = data.get(("views", rank, cols, pattern, stored), [])
            print(rank, cols, pattern, stored, round(row[0] / 1024, 2), round(row[1] / 1000, 2),
                  round(row[2] / 8192, 2), *(round(x / 1000, 2) for x in views))
    print("cols pattern stored | ns/query flat, CSR, CSC, bitmap | us to build CSR, CSC, bitmap | KiB for all four")
    for kind, cols, pattern, stored, method in data:
        if kind == "index" and method == 0:
            rows = [data[kind, cols, pattern, stored, i] for i in range(4)]
            print(cols, pattern, stored, *(round(x[2] / 8192, 2) for x in rows),
                  *(round(x[1] / 1000, 2) for x in rows[1:]), *(round(x[0] / 1024, 2) for x in rows))


if __name__ == "__main__":
    report(sys.argv[1])
