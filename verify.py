from pathlib import Path

import numpy as np


RESULTS = Path(__file__).resolve().parent / "results" / "b2.npz"
METHODS = ("EDM", "M1", "M2", "Official")


def relative_l1(power, target):
    return np.abs(power.astype(np.float64) - target).sum(-1) / target.sum(-1)


def verify():
    with np.load(RESULTS, allow_pickle=False) as archive:
        data = dict(archive)
    if any(not np.isfinite(x).all() for x in data.values()):
        raise ValueError("Nonfinite archive data")
    cond = data["condition"].astype(np.float64)
    target = cond[:, None, :49]
    power = data["power"]
    if cond.shape != (10, 50) or np.any(target < 0) or np.any(target.sum(-1) <= 0):
        raise ValueError("Invalid target")
    if power.shape != (4, 10, 64, 49) or data["predicted_power"].shape != power.shape:
        raise ValueError("Expected 2,560 spectra with 49 orders each")
    if data["bits"].shape != (4, 10, 64, 512) or data["bits"].dtype != np.uint8:
        raise ValueError("Expected binary patterns packed along the last dimension")
    height = data["height"]
    if height.shape != power.shape[:-1] or np.any((height < .75) | (height > 1.25)):
        raise ValueError("Invalid height in micrometres")
    np.testing.assert_allclose(cond[:, -1], np.repeat([.80, .85, .90, .95, 1.00], 2))
    np.testing.assert_array_equal(data["seed"], 4242 + np.arange(10) // 2)
    times = sum(data[key] for key in ("gen_s", "convert_s", "screen_s", "rcwa_s"))
    np.testing.assert_allclose(times, data["total_s"], atol=1e-8, rtol=0)

    # 只按预测功率入围。物理仿真结果用于入围后的选择和独立的全量核对。
    predicted = relative_l1(data["predicted_power"], target)
    shortlist = np.argsort(predicted, axis=-1, kind="stable")[..., :13]
    error = relative_l1(power, target)
    finalists = np.take_along_axis(error, shortlist, axis=-1)
    best = np.take_along_axis(shortlist, finalists.argmin(-1, keepdims=True), axis=-1)[..., 0]
    np.testing.assert_array_equal(best, data["best_slot"])
    np.testing.assert_array_equal(error.argmin(-1), data["full_slot"])
    selected = finalists.min(-1)
    full = error.min(-1)

    # 相邻两题波长与噪声种子相同，互换候选后仍按原题重新选优。
    other = np.arange(10) ^ 1
    swapped = relative_l1(power[:, other], target).min(-1)
    changed = np.unpackbits(data["bits"] ^ data["bits"][:, other], axis=-1)
    print("method     gen(s)  total(s)    top13    all64   swapped   pass  kept  pixels")
    for i, name in enumerate(METHODS):
        passed = np.count_nonzero(selected[i] <= .10)
        kept = np.count_nonzero(best[i] == data["full_slot"][i])
        print(f"{name:9} {np.median(data['gen_s'][i]):7.3f} {np.median(times[i]):9.3f}"
              f" {selected[i].mean():8.3%} {full[i].mean():8.3%} {swapped[i].mean():9.3%}"
              f" {passed:3}/10 {kept:3}/10 {changed[i].mean():7.3%}")
    for label, seconds in (("generation", data["gen_s"]), ("application", times)):
        print(f"EDM / M2 paired median ({label}) = {np.median(seconds[0] / seconds[2]):.2f}x")
    print("M2 winners (zero-based):", best[2].tolist())
    print("M2 relative L1 (%):", (100 * selected[2]).round(3).tolist())


if __name__ == "__main__":
    verify()
