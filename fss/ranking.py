import argparse
from pathlib import Path

import numpy as np

from . import confirm, search_check, section61
from .archive import RESULTS, search_grid


CASES = {250: RESULTS/"section61", 254: RESULTS}
SLOTS = 3
PUBLISHED = RESULTS/"ranking"


def rank(folder):
    """仅使用初筛数据排定名次，长时记录和 Prony 预测不参与排序。"""
    rows = search_check.read_log(folder)
    grids = search_check.grids()
    with np.load(folder/"ga-check.npz", allow_pickle=False) as data:
        levels = data["db"]
        np.testing.assert_array_equal(data["mhz"], np.concatenate(grids))
    if levels.shape != (1000, 909) or len(rows) != 1000 or not np.isfinite(levels).all():
        raise ValueError("Expected all 1,000 short spectra")
    scores = search_check.replay(levels)
    for key, values in scores.items():
        np.testing.assert_allclose(values, [float(r[key]) for r in rows], rtol=0, atol=1e-6)
    dual = ((scores["local0"] == 1) & (scores["local1"] == 1)
            & (np.maximum(scores["valley0_dB"], scores["valley1_dB"]) <= -10.))
    indices = np.flatnonzero(dual)
    if len(indices) < SLOTS:
        raise ValueError("Too few double notches")
    _, _, left, middle, right = np.split(levels, np.cumsum([len(g) for g in grids[:-1]]), axis=1)
    # 单独反转带外项方向，保留原来的八次范数、归一化、谷深项和折衷规则。
    corrected = []
    for i, bands in enumerate(((left, middle), (middle, right))):
        adjacent = np.column_stack(bands)
        penalty = np.maximum(-4. - adjacent, 0.)
        valley = np.minimum(scores[f"valley{i}_dB"] + 10., 0.)
        corrected.append(valley + np.linalg.norm(penalty, ord=8, axis=1)/adjacent.shape[1])
    original = np.maximum(scores["cost0"], scores["cost1"])
    flipped = np.maximum(*corrected)
    floor = scores["outside_min_dB"]
    keys = {
        "printed": (original,),
        "direction": (flipped,),
        "gate": (floor < -4., original),
        "margin": (-floor,),
    }
    orders = {}
    for method, priority in keys.items():
        # 最后以原搜索编号打破平局。
        order = np.lexsort((indices, *(key[indices] for key in reversed(priority))))
        orders[method] = [int(n)+1 for n in indices[order[:SLOTS]]]
    traced = search_check.finalists(scores)
    if (orders["printed"][0] != traced["formula"] or
            orders["margin"] != [traced[k] for k in ("outside", "outside_2", "outside_3")]):
        raise ValueError("The original screening rule was not reproduced")
    print(folder.name, "eligible", len(indices), "of", len(rows))
    for method, numbers in orders.items():
        print(method, numbers, "short outside dB", [round(float(floor[n-1]), 5) for n in numbers])
    return rows, orders, original, flipped


def get_traces(folder, cache, rows, numbers, grid, solve):
    with np.load(folder/"finalists.npz", allow_pickle=False) as saved:
        traces = {str(n): saved[str(n)] for n in numbers if str(n) in saved}
    needed = sorted(set(numbers) - set(map(int, traces)))
    print("Additional full traces", needed, flush=True)
    if solve and needed:
        with np.load(RESULTS/"reference.npz", allow_pickle=False) as ref:
            confirm.solve(cache, rows, needed, ref["air"], grid)
    expected = {f"{n:04d}.npz" for n in needed}
    if {p.name for p in cache.glob("*.npz")} != expected:
        raise ValueError("Unexpected or missing additional records")
    for n in needed:
        with np.load(cache/f"{n:04d}.npz", allow_pickle=False) as rec:
            for key, value in {**grid, "steps": 60000}.items():
                np.testing.assert_equal(rec[key].item(), value)
            np.testing.assert_equal(np.packbits(rec["code"]).tobytes().hex(), rows[n-1]["bits"])
            traces[str(n)] = rec["trace"]
    return traces


def evaluate(um, folder, cache, selection, solve):
    rows, orders, original, flipped = selection
    numbers = sorted({n for order in orders.values() for n in order})
    grid = search_grid(folder)
    np.testing.assert_equal(grid["substrate_mm"], um/1000.)
    traces = get_traces(folder, cache, rows, numbers, grid, solve)
    forecasts = section61.records(folder/"ga-prony.csv")
    if [r["number"] for r in forecasts] != [r["number"] for r in rows]:
        raise ValueError("Prony and selection records differ")
    with np.load(RESULTS/"reference.npz", allow_pickle=False) as ref:
        summary = confirm.report(rows, forecasts, numbers, traces, ref["air"])
    good = set(section61.accepted(summary))
    by_step = {(r["number"], r["steps"]): r for r in summary}
    result = []
    for method, order in orders.items():
        print(um, method, "accepted", [n for n in order if n in good], "of", order)
        for position, n in enumerate(order, 1):
            row = dict(substrate_um=um, method=method, rank=position, number=n,
                       printed=float(original[n-1]), direction=float(flipped[n-1]),
                       outside_8000_dB=float(rows[n-1]["outside_min_dB"]))
            for step in (40000, 60000):
                values = by_step[n,step]
                row[f"pass_{step}"] = int(values["sample_pass"])
                row[f"dense_{step}_dB"] = values["dense_outside_dB"]
                row[f"power_{step}"] = values["power_4_to_30"]
            result.append(dict(**row, accepted=int(n in good)))
    return result


def run(path, solve=False, plan=False):
    selections = {um: rank(folder) for um, folder in CASES.items()}
    if plan:
        return
    summary = []
    for um, folder in CASES.items():
        summary.extend(evaluate(um, folder, path/str(um), selections[um], solve))
    table = path/"top3.csv"
    if solve and not table.exists():
        section61.store_rows(table, summary)
    for actual, saved in zip(summary, section61.records(table), strict=True):
        if saved["method"] != actual["method"] or set(saved) != set(actual):
            raise ValueError("Unexpected ranking table")
        for key, value in actual.items():
            if key != "method":
                np.testing.assert_allclose(value, float(saved[key]), rtol=0, atol=1e-6)
    print("Verified ranking rows:", len(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Compare fixed-pool selection at three long solves per rule")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--plan", action="store_true", help="Only read the short records")
    group.add_argument("--solve", type=Path, help="Compute missing traces in an independent workspace")
    group.add_argument("--results", type=Path, default=PUBLISHED, help="CPU audit of a saved run")
    args = p.parse_args()
    if args.solve and args.solve.resolve().is_relative_to(RESULTS.resolve()):
        raise ValueError("Keep new simulations outside published results")
    run(args.solve or args.results, solve=bool(args.solve), plan=args.plan)
