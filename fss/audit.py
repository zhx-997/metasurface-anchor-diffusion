import argparse
from pathlib import Path

import numpy as np
from scipy.constants import c, epsilon_0
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks

from .archive import DT, RESULTS
from .geometry import PERIOD_MM, REFERENCE
from .response import intensity, outward, spectrum, window


DX = PERIOD_MM*1e-3/120
CASES = {
    "empty": (1., 0., 26.),
    "eps2": (2., 0., 23.),
    "eps4": (4., 0., 18.),
    "eps25": (2.5, .1, 23.),
}


def db(z):
    return 20*np.log10(abs(z))


def sample_plane(data, key, loaded, length=60000):
    air = data["air_load" if loaded else "air"][:length]
    trace = data[key][:length]
    if air.shape != (length, 4) or trace.shape != air.shape:
        raise ValueError("Time histories are incomplete")
    s = spectrum(trace, air, DT)
    # 直接对时序求复数内积，逐一核对两端、论文标注频点与中间频点。
    idx = np.array([0, 728, 880, 1150, 1435, 1716, 1848, 2200, 2204, 3000])
    phase = np.exp(-2j*np.pi*DT*1e9*np.outer(s["ghz"][idx], np.arange(length)))
    w = phase * window(length)
    ref = w @ air
    z = w @ trace
    expected = np.column_stack((z[:, 0]/ref[:, 0]-1, z[:, 1]/ref[:, 0],
                                z[:, 2]/ref[:, 2], z[:, 3]/ref[:, 2]))
    actual = np.column_stack([s[k][idx] for k in ("s11", "cross11", "s21", "cross21")])
    np.testing.assert_allclose(expected, actual, atol=1e-8, rtol=0)
    return s


def remove_propagation(s, er, loss):
    f = s["ghz"]
    n = np.sqrt(er*(1 - 1j*loss*15/f))
    return s["s21"]*np.exp(2j*np.pi*f*1e9/c*(n-1)*143*DX)


def notches(f, value, high):
    levels = db(value)
    peaks, _ = find_peaks(-levels, prominence=3.)
    peaks = peaks[(levels[peaks] <= -10) & (f[peaks] <= high)]
    return np.column_stack((f[peaks], levels[peaks]))


def power(s, index=1.):
    return abs(s["s11"])**2 + abs(s["cross11"])**2 + index*(
        abs(s["s21"])**2 + abs(s["cross21"])**2)


def graph_error(f, response, readout):
    x, values = readout.T
    return float(np.mean(np.abs(np.interp(x, f, db(response))-values)))


def refine(trace, air, centers):
    """由时间序列在粗极小值两侧各 50 MHz 内直接寻找极小点。"""
    t = np.arange(len(trace))*DT
    v = trace[:, 2]*window(len(trace))
    a = air[:, 2]*window(len(air))

    def value(ghz):
        phase = np.exp((-2j*np.pi*1e9*ghz)*t)
        return db(np.sum(phase*v)/np.sum(phase*a))

    refined = []
    for center in centers:
        q = minimize_scalar(value, bounds=(center-.05, center+.05), method="bounded",
                            options={"xatol": 1e-9})
        if not q.success or abs(q.x - center) > .01:
            raise ValueError("Recheck the local frequency bracket")
        refined.append((q.x, q.fun))
    return np.array(refined)


def check_spectra(data, paper):
    np.testing.assert_array_equal(data["code"], REFERENCE)
    if float(data["dt"]) != DT:
        raise ValueError("Time step mismatch")
    curves = {}
    for name, (er, loss, high) in CASES.items():
        finite = sample_plane(data, name, name != "empty")
        f = finite["ghz"]
        select = f <= high
        direct = finite if name == "empty" else sample_plane(data, "direct_"+name, True)
        shift = remove_propagation(direct, er, loss)
        alt = outward(finite, er, loss, 15, 83*DX, .003048)
        rms = float(np.sqrt(np.mean(abs(shift[select]-alt[select])**2)))
        pmax = power(finite)[select].max()
        # 接收面在样品内部。用归一化波导纳的实部把电场比换算为功率比。
        admittance = np.sqrt(er*(1 - 1j*loss*15/f)).real
        pdirect = power(direct, admittance)[select].max()
        if max(pmax, pdirect) > 1.001 or rms > .01:
            raise ValueError(f"Check passivity or the output plane for {name}")
        values = notches(f, shift, high)
        if len(values) != 2:
            raise ValueError(f"Unexpected number of deep valleys in {name} comparison interval")
        print(name, "finite / outgoing (GHz, dB)", notches(f, finite["s21"], high).round(3).tolist(),
              values.round(3).tolist())
        print("  RMS complex", round(rms, 6), "P max (finite, direct)", np.round([pmax, pdirect], 6))
        print("  graph valleys (approx.)", paper[name+"_valleys"].round(3).tolist())
        if name != "eps25":
            print("  graph points", len(paper[name]), "MAE dB (finite, converted, direct)",
                  [round(graph_error(f, z, paper[name]), 4) for z in (finite["s21"], alt, shift)])
            key = "empty" if name == "empty" else "direct_" + name
            air = data["air" if name == "empty" else "air_load"]
            print("  refined (GHz, dB)", refine(data[key], air, values[:, 0]).round(5).tolist())
        for length in (30000, 60000):
            s = sample_plane(data, name, name != "empty", length)
            print(" ", length, notches(f, s["s21"], high).round(3).tolist(),
                  "finite P max 2-32 GHz", round(float(power(s).max()), 6))
        curves[name] = finite["s21"], shift
    extra_cases = ("horizontal", "rounded_thickness") if "rounded_thickness" in data else ("horizontal",)
    for key in extra_cases:
        case = sample_plane(data, key, False)
        print(key, notches(f, case["s21"], 26).round(3).tolist())
    return f, curves


def check_fields(data, paper):
    extra = {}
    for key in ("finite", "loss_tangent", "conductivity"):
        if key != "finite":
            for i, freq in enumerate((10.8, 19.16)):
                loss = data[f"{key}_loss{i}"].item()
                sigma = 2*np.pi*15e9*epsilon_0*2.5*loss
                tangent = loss*15/freq
                np.testing.assert_allclose(tangent if key=="loss_tangent" else sigma, .1, atol=1e-12)
                z = sample_plane(data, f"{key}{i}", True)
                shifted = remove_propagation(z, 2.5, loss)
                idx = np.argmin(abs(z["ghz"]-freq))
                print(key, freq, "GHz, S/m, tan, dB", np.round([sigma, tangent, db(shifted[idx])], 5))
                extra[f"{key}{i}"] = shifted
            print("  Field DFT discrepancies", data[key+"_deviation"])
        e = intensity(data[key+"_field"])
        if e.shape != (2, 120, 120) or not np.isfinite(e).all():
            raise ValueError("Invalid field arrays")
        top = np.argsort(e.reshape(2, -1), axis=1, kind="stable")[:, -144:]
        print(key, "strongest 1% overlap", len(np.intersect1d(*top)), "of 144")
        print("  rank correlations (rows: upper, lower, columns: 10.8, 19.16)")
        print(paper["rho_"+key][:, 0, 0].round(4))
        print("  interior only", paper["rho_"+key][:, 1, 0].round(4))
    return extra


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=RESULTS)
    args = p.parse_args()
    with np.load(args.results/"reference.npz", allow_pickle=False) as archive:
        data = dict(archive)
    with np.load(args.results/"digitized.npz", allow_pickle=False) as figures:
        check_spectra(data, figures)
        check_fields(data, figures)
