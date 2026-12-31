import argparse
from pathlib import Path

import numpy as np

from .archive import DT, RESULTS, search_grid
from .audit import notches, power
from .geometry import REFERENCE, corner_contacts, expand
from .objective import evaluate
from .response import spectrum
from .search_check import read_log


def solve(code, grid):
    from .fdtd import Grid, Solver

    result = {}
    for er in (2, 4):
        solver = Solver(Grid(**{**grid, "steps":60000, "sample_mm":3.048, "sample_er":float(er)}))
        result[f"eps{er}"] = solver.run(code, "y")
        print("Loaded", er, flush=True)
        del solver
    return result


def report(code, unladen, loaded):
    with np.load(RESULTS/"reference.npz", allow_pickle=False) as data:
        air, extended = data["air"], data["air_load"]
    print("Distance from Howard", np.count_nonzero(REFERENCE != code), "bits, area",
          float(expand(code).mean()), "point contacts", int(corner_contacts(expand(code)).sum()))
    for trace in (unladen, loaded["eps2"], loaded["eps4"]):
        if trace.shape != (60000, 4) or not np.isfinite(trace).all():
            raise ValueError("Expected 60,000 steps in each loading record")
    rows = []
    for length in (40000, 60000):
        for name, high, trace, ref in [("empty", 30., unladen, air),
                                       ("eps2", 23., loaded["eps2"], extended),
                                       ("eps4", 18., loaded["eps4"], extended)]:
            s = spectrum(trace[:length], ref[:length], DT)
            if name == "empty" and not evaluate(s)["sample_pass"]:
                raise ValueError("The unloaded candidate failed confirmation")
            maximum = power(s)[s["ghz"] <= high].max()
            valleys = notches(s["ghz"], s["s21"], high)
            print(name, length, "steps", valleys.round(4).tolist(), "peak power", round(float(maximum), 6))
            rows.append(dict(case=name, steps=length, high_GHz=high,
                             notches=valleys.tolist(), peak_power=float(maximum)))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--solve", type=int)
    parser.add_argument("--history", type=Path, default=RESULTS)
    parser.add_argument("--confirmed", type=Path)
    parser.add_argument("--file", type=Path, default=RESULTS/"loaded.npz")
    args = parser.parse_args()
    rows = read_log(args.history)
    grid = search_grid(args.history)
    if args.solve is not None:
        number = args.solve
        if not 1 <= number <= len(rows) or args.file.exists():
            raise ValueError("Check candidate number and output path")
        code = np.unpackbits(np.frombuffer(bytes.fromhex(rows[number-1]["bits"]), dtype=np.uint8))
        with np.load(args.confirmed/f"{number:04d}.npz", allow_pickle=False) as rec:
            np.testing.assert_array_equal(code, rec["code"])
            np.testing.assert_equal(rec["substrate_mm"].item(),grid["substrate_mm"])
            baseline = rec["trace"]
        solved = solve(code,grid)
        report(code, baseline, solved)
        with args.file.open("xb") as stream:
            np.savez_compressed(stream, number=number, code=code, substrate_mm=grid["substrate_mm"], **solved)
    else:
        with np.load(args.file, allow_pickle=False) as rec, np.load(args.history/"finalists.npz", allow_pickle=False) as verified:
            number = int(rec["number"])
            if "substrate_mm" in rec:
                np.testing.assert_equal(rec["substrate_mm"].item(),grid["substrate_mm"])
            elif args.file.resolve() != (RESULTS/"loaded.npz").resolve() or grid["substrate_mm"] != .254:
                raise ValueError("Unlabelled loading record outside the original control")
            if np.packbits(rec["code"]).tobytes().hex() != rows[number-1]["bits"]:
                raise ValueError("Incorrect pattern in the loading check")
            report(rec["code"], verified[str(number)], rec)
