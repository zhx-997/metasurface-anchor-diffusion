import argparse
import csv
from pathlib import Path

import numpy as np

from .archive import DT, RESULTS, search_grid
from .audit import db, power, refine
from .objective import PASSBANDS, evaluate
from .prony import extend
from .response import spectrum
from .search_check import check, read_log


def solve(folder, rows, numbers, air, grid):
    from dataclasses import asdict

    from .fdtd import Grid, Solver
    from .genetic import save

    folder.mkdir(parents=True, exist_ok=True)
    model = Grid(**{**grid, "steps":60000})
    solver = Solver(model)
    verified = {}
    for number in numbers:
        code = np.unpackbits(np.frombuffer(bytes.fromhex(rows[number-1]["bits"]), dtype=np.uint8))
        path = folder/f"{number:04d}.npz"
        if not path.exists():
            trace = solver.run(code, "y")
            save(path, code=code, trace=trace, **asdict(model))
        with np.load(path, allow_pickle=False) as d:
            np.testing.assert_array_equal(d["code"], code)
            for k, value in asdict(model).items():
                np.testing.assert_equal(d[k].item(), value)
            verified[str(number)] = d["trace"]
        print(number, evaluate(spectrum(verified[str(number)], air, DT)), flush=True)
    return verified


def report(rows, forecasts, numbers, verified, air):
    if sorted(map(int, verified.keys())) != numbers:
        raise ValueError("Verification archive does not match the selection rule")
    summary = []
    for number in numbers:
        trace = verified[str(number)]
        if trace.shape != (60000, 4) or not np.isfinite(trace).all():
            raise ValueError(f"Invalid full-length record for candidate {number}")
        row = rows[number-1]
        estimate, _, _, _ = extend(trace[:8000], 97)
        predicted = spectrum(estimate, air, DT)
        for key, value in evaluate(predicted).items():
            np.testing.assert_allclose(value, float(forecasts[number-1][key]), rtol=0, atol=1e-5)
        for length in (8000, 40000, 60000):
            s = spectrum(trace[:length], air[:length], DT)
            scores = evaluate(s)
            if length == 8000:
                for key, value in scores.items():
                    np.testing.assert_allclose(value, float(row[key]), rtol=0, atol=1e-6)
            mask = (s["ghz"] >= 4.) & (s["ghz"] <= 30.)
            band_power = power(s)[mask]
            max_in_band = band_power.max()
            outside = np.logical_or.reduce([(s["ghz"] >= a) & (s["ghz"] <= b) for a, b in PASSBANDS])
            outside_db = db(s["s21"][outside])
            bottom = float(outside_db.min())
            summary.append(dict(number=number, steps=length, **scores,
                                power_4_to_30=float(max_in_band), dense_outside_dB=bottom))
            print(number, length, "steps, 4-30 GHz max power", round(float(max_in_band), 6),
                  {k: round(v, 5) for k, v in scores.items()})
            if length == 60000:
                print("Dense outside minimum", round(bottom, 5), "dB at",
                      round(float(s["ghz"][outside][outside_db.argmin()]), 2), "GHz, peak band power at",
                      round(float(s["ghz"][mask][band_power.argmax()]), 2), "GHz")
                indices = [scores[f"f{i}_GHz"] for i in (0, 1) if scores[f"local{i}"]]
                print("Refined valleys", refine(trace, air, indices).round(5).tolist())
                error = np.linalg.norm((s["s21"]-predicted["s21"])[mask])/np.linalg.norm(s["s21"][mask])
                print("Prony S21 relative L2 (4-30 GHz)", f"{error:.6%}")
    return summary


def run(results, output=None):
    grid = search_grid(results)
    rows = read_log(results)
    with (results/"ga-prony.csv").open(encoding="utf-8", newline="") as stream:
        forecasts = list(csv.DictReader(stream))
    if [r["number"] for r in forecasts] != [r["number"] for r in rows]:
        raise ValueError("Prony results and search history differ")
    passed = {int(r["number"]) for r in forecasts if int(r["sample_pass"])}
    with np.load(results/"ga-check.npz", allow_pickle=False) as data:
        numbers = sorted(set(check(rows, data["db"]).values()) | passed)
    with np.load(RESULTS/"reference.npz", allow_pickle=False) as data:
        air = data["air"]
    if output is not None:
        verified = solve(output, rows, numbers, air, grid)
        summary = report(rows, forecasts, numbers, verified, air)
        with (results/"finalists.npz").open("xb") as stream:
            np.savez_compressed(stream, **verified)
        with (results/"confirmed.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(summary)
    else:
        with np.load(results/"finalists.npz", allow_pickle=False) as data:
            summary = report(rows, forecasts, numbers, data, air)
        with (results/"confirmed.csv").open(encoding="utf-8", newline="") as stream:
            for saved, row in zip(csv.DictReader(stream), summary, strict=True):
                for key, value in row.items():
                    np.testing.assert_allclose(value, float(saved[key]), atol=1e-6, rtol=0)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--solve", type=Path)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    run(args.results, args.solve)
