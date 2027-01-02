import numpy as np

from b2.budget import shortlist
from verify_mixing import DATA, LEVELS, LIMIT, MODES, check_targets, load, relative


def replay(archive, conditions):
    # 每种规则单独占 13 个名额。实际误差只在名次固定后按坐标读取。
    rankings = [[shortlist(pred, c, first=k) for k in (*range(14), None)]
                for pred, c in zip(archive["pred"], conditions, strict=True)]
    lookup = {tuple(a): p for a,p in zip(archive["address"], archive["power"], strict=True)}
    errors = []
    for i, (arms, c) in enumerate(zip(rankings, conditions, strict=True)):
        top = archive["kept"][i]
        row = []
        for arm in arms:
            if len(set(map(tuple, arm))) != 13 or any(n not in top[stage] for stage,n in arm):
                raise ValueError("A rule spent extra solves or used a diagnostic record")
            power = np.stack([lookup[i,stage,n] for stage,n in arm])
            row.append(relative(power, c).min())
        for stage, column in ((0, 13), (1, 0)):
            np.testing.assert_array_equal(arms[column][:,1], top[stage])
            best = archive["best"][i,stage]
            np.testing.assert_allclose(row[column], relative(lookup[i,stage,best], c), atol=1e-10)
        errors.append(row)
    return np.asarray(errors)


def summarize(errors, test):
    # 固定配额只由原比较组决定，均值相等时优先保留更多第一步候选。
    mean = errors[~test,:14].mean(0)
    quota = int(13 - mean[::-1].argmin())
    out = errors[test]
    best_of_both = np.minimum(out[:,0], out[:,13])
    if np.any(out < best_of_both[:,None] - 1.e-10):
        raise ArithmeticError("A 13-slot subset beat the minimum over its superset")
    for name, choice in (("first",out[:,13]), ("second",out[:,0]), ("merge",out[:,14]),
                         (f"quota-{quota}",out[:,quota]), ("both-26",best_of_both)):
        yield (name, round(100*float(choice.mean()),4), int((choice <= LIMIT).sum()),
               int((choice > out[:,13]+1.e-10).sum()), int((choice < out[:,13]-1.e-10).sum()))


if __name__ == "__main__":
    check_targets()
    targets = load(DATA/"targets.npz")
    print("Each entry: rule, mean error (%), passes, worse than first, better than first")
    for mode in MODES:
        for level in LEVELS:
            label = f"{mode}_{level:03d}"
            errors = replay(load(DATA/f"{label}.npz"), targets["condition"])
            print(label, list(summarize(errors, targets["confirm"].astype(bool))))
