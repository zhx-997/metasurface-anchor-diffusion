import csv
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parent / "results" / "lambda"
MODES = ("repeat", "varied")
LEVELS = (0, 25, 50, 75, 100)
LIMIT = .10


def load(path):
    with np.load(path, allow_pickle=False) as f:
        data = dict(f)
    if any(x.dtype.kind not in "biuf" or not np.isfinite(x).all() for x in data.values()):
        raise ValueError(f"Invalid numeric archive: {path.name}")
    return data


def relative(power, target):
    ref = target[..., :49].astype(np.float64)
    if power.shape[-1] != 49 or power.min() < 0 or ref.min() < 0 or ref.sum(-1).min() <= 0:
        raise ValueError("Invalid power or target")
    return np.abs(power - ref).sum(-1) / ref.sum(-1)


def describe(e):
    a, b = e.T
    return (a.mean(), b.mean(), (b-a).mean(), int((b>a).sum()),
            int((a<=LIMIT).sum()), int((b<=LIMIT).sum()))


def check_targets():
    d = load(DATA / "targets.npz")
    c = d["condition"]
    if c.shape != (40, 50) or np.unique(d["reference_bits"], axis=0).shape != (40, 512):
        raise ValueError("Expected forty distinct targets")
    np.testing.assert_allclose(c[:, 49], np.repeat([.8,.85,.9,.95,1.], 8), atol=1e-7)
    np.testing.assert_array_equal(d["seed"], 231090 + np.arange(40)//2)
    np.testing.assert_array_equal(d["confirm"], np.arange(40)%8 >= 4)
    np.testing.assert_equal(int((d["sigma"] == .25).sum()), 132)
    np.testing.assert_equal(len(np.unique(d["order_varied"])), 250)
    np.testing.assert_array_equal(np.sort(d["order_repeat"].reshape(128,4), axis=1),
                                  np.tile(np.sort(d["rows"]), (128,1)))
    residual = relative(d["reference_power"], c)
    if residual.max() > .001:
        raise ArithmeticError("Reference calculation differs from target")
    return d


def arm(targets, mode, level, table):
    d = load(DATA / f"{mode}_{level:03d}.npz")
    c = targets["condition"]
    if (d["bits"].shape != (40,2,64,512) or d["raw"].shape != (40,2,64)
            or d["pred"].shape != (40,2,64,49) or d["address"].shape != (len(d["power"]),3)):
        raise ValueError("Invalid candidate archive")
    pred = relative(d["pred"], c[:,None,None,:])
    top = np.argsort(pred, axis=2, kind="stable")[:, :, :13]
    np.testing.assert_array_equal(top, d["kept"])
    # 未求解的位置保持未定义，初筛只用预测功率。
    address = d["address"].astype(int)
    if len(np.unique(address, axis=0)) != len(address) or (address<0).any() or (address>=[40,2,64]).any():
        raise ValueError("Duplicate or invalid simulation addresses")
    err = np.full((40,2,64), np.nan)
    err[tuple(address.T)] = relative(d["power"], c[address[:,0]])
    finalists = np.take_along_axis(err, top, axis=2)
    if not np.isfinite(finalists).all():
        raise ArithmeticError("Missing finalist")
    slot = np.take_along_axis(top, finalists.argmin(2,keepdims=True), 2)[...,0]
    np.testing.assert_array_equal(slot, d["best"])
    best = finalists.min(2)
    for j in range(40):
        row = table[mode, level, j]
        split = "confirm" if targets["confirm"][j] else "compare"
        if row["split"] != split or int(row["seed"]) != targets["seed"][j]:
            raise ValueError("Wrong holdout or seed")
        random = np.random.default_rng(610900+j//2).choice(64,2,replace=False)
        for stage, key in enumerate(("first","end")):
            indices = np.union1d(top[j,stage], np.r_[slot[j], random])
            np.testing.assert_array_equal(np.flatnonzero(np.isfinite(err[j,stage])), indices)
            np.testing.assert_equal(slot[j,stage], int(row[f"slot{stage+1}"]))
            values = [best[j,stage], *err[j,stage,slot[j]], err[j,stage,random].mean(),
                      np.clip(float(d["raw"][j,stage,slot[j,stage]]),.75,1.25)*1000]
            fields = [key, key+"_at1", key+"_at2", key+"_fixed", key+"_height_nm"]
            np.testing.assert_allclose(values, [float(row[f]) for f in fields], rtol=1e-10, atol=1e-11)
            np.testing.assert_equal(int(row[key+"_clipped"]), int(((d["raw"][j,stage]<.75) |
                                    (d["raw"][j,stage]>1.25)).sum()))
        np.testing.assert_equal(int(row["solves"]), int(np.isfinite(err[j]).sum()))
        np.testing.assert_allclose(float(row["delta"]), best[j,1]-best[j,0], atol=1e-12)
    practice = relative(d["practice_power"], np.tile(targets["practice_condition"], (8,1))[:,None,:])
    if practice.shape != (32,2):
        raise ValueError("Practice archive incomplete")
    return practice, best, len(address)


def orders(targets):
    z = load(DATA / "orders.npz")
    np.testing.assert_array_equal(z["order"], [7,11,13,15])
    np.testing.assert_array_equal(z["bits"][0], targets["reference_bits"][23])
    np.testing.assert_equal(z["height"][0], targets["reference_um"][23])
    if z["power"].shape != (4,11,49) or z["energy"].shape != (4,11,2) or np.max(abs(z["energy"]-1)) > .05:
        raise ValueError("Invalid order check")
    for i,level in enumerate(LEVELS):
        d = load(DATA / f"varied_{level:03d}.npz")
        for t in (0,1):
            j = 1 + i*2 + t
            a = d["best"][23,t]
            np.testing.assert_array_equal(z["bits"][j], d["bits"][23,t,a])
            np.testing.assert_equal(z["height"][j], np.clip(float(d["raw"][23,t,a]),.75,1.25))
            pos, = np.flatnonzero((d["address"] == [23,t,a]).all(1))
            np.testing.assert_allclose(z["power"][0,j], d["power"][pos], rtol=2e-4, atol=2e-5)
    fixed = relative(z["power"][:,2::2], targets["condition"][23])
    paired = relative(z["power"][:,2::2], z["power"][:,:1])
    for i,order in enumerate(z["order"]):
        print("target 23", order, "fixed %", np.round(100*fixed[i],3),
              "same order %", np.round(100*paired[i],3))


def main():
    targets = check_targets()
    with (DATA / "by_target.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    table = {(r["mode"],round(float(r["mixture"])*100),int(r["target"])):r for r in rows}
    if len(table) != 400 or len(rows) != len(table):
        raise ValueError("Expected 400 unique result rows")
    output = {}
    count = 0
    for m in MODES:
        for k in LEVELS:
            p, b, n = arm(targets,m,k,table)
            output[m,k] = (p,b)
            count += n
    # 选择只用比较组。每个波长的后四道题用于确认。
    test = targets["confirm"]
    for m in MODES:
        def objective(k):
            x,y,change,*_ = describe(output[m,k][1][~test])
            return change, y, k
        winner = min(LEVELS,key=objective)
        print(m, "selected lambda",winner/100)
        print("split       lambda    first   second   delta(pp) worse passes")
        for k in LEVELS:
            practice, b = output[m,k]
            for tag, e in (("practice",practice),("compare",b[~test]),("confirm",b[test]),("all",b)):
                first,second,delta,worse,n1,n2 = describe(e)
                print(f"{tag:10} {k/100:6.2f} {first:9.3%} {second:8.3%} {100*delta:+9.3f}"
                      f" {worse:2}/{len(e):2} {n1:2} -> {n2:2}")
    np.testing.assert_equal(count,11750)
    print(count, "solver outputs checked on forty targets")
    orders(targets)


if __name__=="__main__":
    main()
