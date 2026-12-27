import numpy as np
from scipy.signal import find_peaks


WINDOWS = ((10., 14.), (20., 24.))
PASSBANDS = ((4., 8.), (16., 18.), (26., 30.))


def evaluate(s):
    """式 (6.1) 用于搜索。文字中的传输门槛单独判定。"""
    f = s["ghz"]
    if f.shape != (3001,) or not np.allclose(f, np.linspace(2, 32, 3001), atol=1e-10, rtol=0):
        raise ValueError("Expected 2 to 32 GHz at 10 MHz intervals")
    amplitude = np.abs(s["s21"])
    if not np.isfinite(amplitude).all() or (amplitude <= 0).any():
        raise ValueError("Undefined dB spectrum")
    db = 20*np.log10(amplitude)
    power = sum(abs(s[key])**2 for key in ("s11", "s21", "cross11", "cross21"))
    if not np.isfinite(power).all():
        raise ValueError("Nonfinite power")
    pass_ids = [np.arange(round((a-2)*100), round((b-2)*100)+1, 10) for a, b in PASSBANDS]
    local, _ = find_peaks(-db)
    result = {}
    good = True
    for j, (low, high) in enumerate(WINDOWS):
        idx = np.flatnonzero((f >= low) & (f <= high))
        m = int(idx[db[idx].argmin()])
        outside = db[np.concatenate(pass_ids[j:j+2])]
        first = min(0., db[m] + 10.)
        second = np.linalg.norm(np.minimum(0., -4. - outside), ord=8) / len(outside)
        result[f"cost{j}"] = float(first + second)
        result[f"f{j}_GHz"] = float(f[m])
        result[f"valley{j}_dB"] = float(db[m])
        result[f"local{j}"] = int(m in local)
        good = good and m in local and db[m] <= -10.
    result["outside_min_dB"] = float(db[np.concatenate(pass_ids)].min())
    result["max_power"] = float(power.max())
    result["sample_pass"] = int(good and result["outside_min_dB"] >= -4.)
    return result
