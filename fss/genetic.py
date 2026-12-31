import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import random
from time import perf_counter

from deap import base, tools
import numpy as np

from .objective import evaluate, PASSBANDS, WINDOWS
from .response import spectrum
from .search_check import read_log


class Cost(base.Fitness):
    weights = (-1., -1.)


class Individual(list):
    def __init__(self, values):
        super().__init__(values)
        self.fitness = Cost()


def proposals(population, size, seen):
    # 初代完全随机。后续用非支配等级和拥挤距离选择，交叉后独立翻位。
    children = []
    while len(children) < size:
        if not population:
            batch = [Individual(random.choices((0, 1), k=120)) for _ in range(size)]
        else:
            batch = [Individual(p) for p in tools.selTournamentDCD(population, size)]
            for a, b in zip(batch[::2], batch[1::2], strict=True):
                tools.cxTwoPoint(a, b)
                tools.mutFlipBit(a, indpb=1/120)
                tools.mutFlipBit(b, indpb=1/120)
        for child in batch:
            key = tuple(child)
            if key not in seen:
                children.append(child)
                seen.add(key)
            if len(children) == size:
                break
    return children


def save(path, **arrays):
    partial = path.with_suffix(".partial")
    with partial.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    partial.rename(path)


def search(root, seed, steps, substrate=.254):
    from .fdtd import Grid, Solver
    from .reference import slab

    size, generations = 40, 25
    if substrate <= 0 or not np.isfinite(substrate):
        raise ValueError("Expected a positive substrate thickness in mm")
    g = Grid(steps=steps, substrate_mm=substrate)
    root.mkdir(exist_ok=True, parents=True)
    protocol = dict(grid=asdict(g), seed=seed, population=size, generations=generations,
                    windows=WINDOWS, passbands=PASSBANDS, pass_step_GHz=.1,
                    pol="y", crossover="two-point", mutation=1/120, selection="NSGA-II",
                    fitness="Howard (6.1), minimize both printed terms", steps=steps)
    settings = json.dumps(protocol, allow_nan=False, indent=2)
    plan = root/"protocol.json"
    if plan.exists():
        if plan.read_text(encoding="utf-8") != settings:
            raise ValueError("Search protocol mismatch")
    else:
        plan.write_text(settings, encoding="utf-8")
    random.seed(seed)
    solver = Solver(g)
    air = solver.run(empty=True)
    blank = solver.run()
    slab(g, spectrum(blank, air, g.dt))
    if not (root/"air.npz").exists():
        save(root/"air.npz", trace=air, slab=blank, **asdict(g))
    with np.load(root/"air.npz", allow_pickle=False) as cal:
        np.testing.assert_array_equal(air, cal["trace"])
        np.testing.assert_array_equal(blank, cal["slab"])
    population, seen, rows = [], set(), []
    start = perf_counter()
    for generation in range(generations):
        children = proposals(population, size, seen)
        for child in children:
            number = len(rows) + 1
            path = root/f"{number:04d}.npz"
            code = np.asarray(child, dtype=np.uint8)
            if path.is_file():
                with np.load(path, allow_pickle=False) as stored:
                    np.testing.assert_array_equal(stored["code"], code)
                    trace = stored["trace"]
                    seconds = float(stored["seconds"])
            else:
                tick = perf_counter()
                trace = solver.run(code, "y")
                seconds = perf_counter()-tick
                save(path, trace=trace, code=code, seconds=seconds)
            scores = evaluate(spectrum(trace, air, g.dt))
            child.fitness.values = scores["cost0"], scores["cost1"]
            rows.append(dict(number=number, generation=generation, bits=np.packbits(code).tobytes().hex(),
                             **scores, seconds=seconds))
            if number % 10 == 0 or scores["sample_pass"] or number == 1:
                print(number, round(perf_counter()-start, 1), "s, preliminary passes",
                      sum(r["sample_pass"] for r in rows), "last", scores, flush=True)
        population = tools.selNSGA2(population + children, size)
        with (root/"history.partial").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (root/"history.partial").replace(root/"history.csv")
    if len(seen) != 1000 or len(rows) != len(seen):
        raise ArithmeticError("Incorrect number of unique cells")


def replay(root):
    cfg = json.loads((root/"protocol.json").read_text(encoding="utf-8"))
    rows = read_log(root)
    size = cfg["population"]
    if size != 40 or len(rows) % size or not 0 < len(rows) <= size*cfg["generations"]:
        raise ValueError("Unexpected record count")
    random.seed(cfg["seed"])
    population, seen = [], set()
    for start in range(0, len(rows), size):
        children = proposals(population, size, seen)
        for row, child in zip(rows[start:start+size], children, strict=True):
            if np.packbits(np.asarray(child, dtype=np.uint8)).tobytes().hex() != row["bits"]:
                raise ValueError(f"Seed replay mismatch at candidate {row['number']}")
            child.fitness.values = float(row["cost0"]), float(row["cost1"])
        population = tools.selNSGA2(population + children, size)
    print(len(rows)//size, "complete generations,", len(seen), "distinct patterns reproduced")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--substrate", type=float, default=.254,
                   help="Support thickness in mm: 0.25 in section 6.1, 0.254 in the inch-based control")
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    if args.replay:
        replay(args.output)
    else:
        search(args.output, args.seed, args.steps, args.substrate)
