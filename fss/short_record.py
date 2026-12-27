import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from .archive import DT, RESULTS
from .objective import evaluate
from .prony import extend
from .response import spectrum
from .search_check import read_log


def replay(source, cache=None):
    rows = read_log(source)
    if cache is not None:
        cache.mkdir(exist_ok=True, parents=True)
    with np.load(RESULTS/"reference.npz", allow_pickle=False) as ref:
        air = ref["air"]
    with np.load(source/"air.npz", allow_pickle=False) as d:
        np.testing.assert_array_equal(d["trace"], air[:8000])
    for row in rows:
        number = int(row["number"])
        path = source/f"{number:04d}.npz"
        if cache is not None:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            saved = cache/f"{number:04d}.npz"
            if saved.is_file():
                with np.load(saved, allow_pickle=False) as record:
                    if str(record["sha256"]) != digest or str(record["bits"]) != row["bits"]:
                        raise ValueError("Prony checkpoint source changed")
                    yield {k: record[k].item() for k in record.files if k not in ("sha256", "bits")}
                continue
        with np.load(path, allow_pickle=False) as d:
            if np.packbits(d["code"]).tobytes().hex() != row["bits"]:
                raise ValueError("Code mismatch")
            estimate, rank, modes, residual = extend(d["trace"], 97)
        s = spectrum(estimate, air, DT)
        result = dict(number=number, rank=rank, modes=modes, residual=residual, **evaluate(s))
        if cache is not None:
            with saved.open("xb") as stream:
                np.savez(stream, sha256=digest, bits=row["bits"], **result)
        yield result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    rows = []
    for row in replay(args.source, args.cache):
        rows.append(row)
        if len(rows) % 100 == 0 or row["sample_pass"]:
            print(len(rows), "Prony passes", sum(r["sample_pass"] for r in rows), flush=True)
    valid = [r for r in rows if r["local0"] and r["local1"]
             and max(r["valley0_dB"], r["valley1_dB"]) <= -10]
    print(len(rows), "cells,", len(valid), "dual notches")
    print("Best outside", max(valid, key=lambda r: r["outside_min_dB"]))
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
