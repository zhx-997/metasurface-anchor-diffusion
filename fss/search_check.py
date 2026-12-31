import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .archive import DT, RESULTS
from .response import window


def grids():
    # 以 MHz 为单位独立构造检查频点。每个谷的两端各多留一个邻点。
    low = np.arange(9990, 14011, 10)
    high = np.arange(19990, 24011, 10)
    left = np.arange(4000, 8001, 100)
    middle = np.arange(16000, 18001, 100)
    right = np.arange(26000, 30001, 100)
    return low, high, left, middle, right


def replay(magnitude_db):
    lo, hi, a, b, c = grids()
    split = np.cumsum([len(k) for k in (lo, hi, a, b)])
    region0, region1, left, middle, right = np.split(magnitude_db, split, axis=1)
    output = {}
    outside = np.column_stack((left, middle, right)).min(1)
    accepted = outside >= -4.
    for i, (mhz, region, adjacent) in enumerate(((lo, region0, np.column_stack((left, middle))),
                                                  (hi, region1, np.column_stack((middle, right))))):
        r = np.arange(len(region))
        j = region[:, 1:-1].argmin(1)+1
        valley = region[r, j]
        local = (region[r, j-1] > valley) & (region[r, j+1] > valley)
        penalty = np.sum(np.maximum(adjacent+4., 0.)**8, axis=1)**.125/adjacent.shape[1]
        output[f"cost{i}"] = np.minimum(0., valley+10.)+penalty
        output[f"f{i}_GHz"] = mhz[j]/1000.
        output[f"valley{i}_dB"] = valley
        output[f"local{i}"] = local.astype(int)
        accepted &= local & (valley <= -10.)
    output.update(outside_min_dB=outside, sample_pass=accepted.astype(int))
    return output


def read_log(root):
    with (root/"history.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len({row["bits"] for row in rows}) != len(rows):
        raise ValueError("Repeated candidate")
    for k, row in enumerate(rows):
        if int(row["number"]) != k+1 or int(row["generation"]) != k//40:
            raise ValueError("Incomplete generations")
    return rows


def checked_spectra(root, rows):
    # 对原始时序直接积分，独立于搜索时的 Zoom FFT。
    with np.load(root/"air.npz", allow_pickle=False) as a:
        air = a["trace"][:, 2]
        if len(air) != 8000:
            raise ValueError("Expected 8,000 time steps")
    f = np.concatenate(grids())*1e6
    dft = np.exp((-2j*np.pi*DT)*np.outer(f, np.arange(len(air)))) * window(len(air))
    incident = dft @ air
    batches = []
    for start in range(0, len(rows), 40):
        traces = []
        for row in rows[start:start+40]:
            with np.load(root/f"{int(row['number']):04d}.npz", allow_pickle=False) as d:
                if np.packbits(d["code"]).tobytes().hex() != row["bits"]:
                    raise ValueError("Pattern and evaluation do not agree")
                traces.append(d["trace"][:, 2])
        response = (np.stack(traces) @ dft.T)/incident
        batches.append(20*np.log10(abs(response)))
    return np.vstack(batches)


def finalists(scores):
    depths = np.maximum(scores["valley0_dB"], scores["valley1_dB"])
    local = (scores["local0"] == 1) & (scores["local1"] == 1)
    dual = np.flatnonzero(local & (depths <= -10))
    if not len(dual):
        raise ValueError("No double-notch solution for re-evaluation")
    # 同时核对印刷式的两目标折衷与文字带外条件最好的双谷候选。
    worst = np.maximum(scores["cost0"], scores["cost1"])
    selected = {"formula": int(dual[worst[dual].argmin()])+1,
                "outside": int(dual[scores["outside_min_dB"][dual].argmax()])+1}
    order = dual[np.argsort(-scores["outside_min_dB"][dual], kind="stable")]
    for rank, i in enumerate(order[1:3], start=2):
        selected[f"outside_{rank}"] = int(i)+1
    for i in np.flatnonzero(scores["sample_pass"]):
        selected[f"pass_{i+1}"] = int(i)+1
    return selected


def check(rows, levels):
    if levels.shape != (len(rows), sum(map(len, grids()))) or not np.isfinite(levels).all():
        raise ValueError("Missing spectrum samples")
    scores = replay(levels)
    for key, vector in scores.items():
        np.testing.assert_allclose(vector, [float(row[key]) for row in rows], atol=1e-6, rtol=0)
    dual = ((scores["local0"] == 1) & (scores["local1"] == 1) &
            (scores["valley0_dB"] <= -10) & (scores["valley1_dB"] <= -10))
    print("Candidates", len(rows), "dual", int(dual.sum()), "passed", int(scores["sample_pass"].sum()))
    selected = finalists(scores)
    print("Verification set", selected)
    for number in sorted(set(selected.values())):
        print(number, {k: round(float(v[number-1]), 5) for k, v in scores.items()})
    return selected


def export(source, dest, *, include_timing=True):
    rows = read_log(source)
    settings = json.loads((source/"protocol.json").read_text(encoding="utf-8"))
    if len(rows) != 1000 or settings["steps"] != 8000:
        raise ValueError("Publication requires all 1,000 trials")
    levels = checked_spectra(source, rows)
    check(rows, levels)
    if not include_timing:
        rows = [{k:v for k,v in row.items() if k!="seconds"} for row in rows]
    dest.mkdir(parents=True, exist_ok=True)
    with (dest/"ga-check.npz").open("xb") as f:
        np.savez_compressed(f, db=levels, mhz=np.concatenate(grids()))
    with (dest/"history.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (dest/"protocol.json").open("x", encoding="utf-8") as f:
        json.dump(settings, f, allow_nan=False, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", type=Path)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    if args.export:
        export(args.export, args.results)
    with np.load(args.results/"ga-check.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["mhz"], np.concatenate(grids()))
        check(read_log(args.results), archive["db"])
