import argparse
import csv
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.linalg import lstsq

from .archive import DT, RESULTS
from .audit import CASES, db, notches, power
from .response import spectrum


def extend(short, order, steps=60000):
    """按附录 C 反向拟合衰减模态，保留全部实际采样，只预测后续时段。"""
    if short.shape != (8000, 4) or steps <= len(short) or not np.isfinite(short).all():
        raise ValueError("Expected exactly the first 8,000 field samples")
    start, stride = 3200, 32
    tail = short[start::stride]
    # 正、反方向同偏振记录共享模态，四个监测通道分别拟合模态系数。
    backwards = tail[::-1, ::2]
    if order <= 0 or order >= len(tail):
        raise ValueError("Invalid prediction order")
    rows = sliding_window_view(backwards, order+1, axis=0).reshape(-1, order+1)
    coeff, _, rank, _ = lstsq(rows[:, :-1], rows[:, -1], cond=1e-5)
    roots = np.roots(np.r_[1., -coeff[::-1]])
    modes = 1 / roots[np.abs(roots) > 1].conj()
    if not len(modes):
        raise ArithmeticError("No forward decaying modes")
    rates = np.log(modes.astype(np.complex128))/stride
    basis = np.exp(np.outer(np.arange(0, len(short)-start, stride), rates))
    residues, _, _, _ = lstsq(basis, tail, cond=1e-5)
    residual = np.linalg.norm((basis@residues).real-tail)/np.linalg.norm(tail)
    continuation = np.exp(np.outer(np.arange(len(short)-start, steps-start), rates))@residues
    if not np.isfinite(continuation).all():
        raise FloatingPointError("Invalid time extrapolation")
    return np.vstack((short, continuation.real)), rank, len(modes), float(residual)


def compare(name, measured, air, high):
    actual = spectrum(measured, air, DT)
    band = actual["ghz"] <= high
    peaks = notches(actual["ghz"], actual["s21"], high)
    slots = np.rint((peaks[:, 0]-2.)*100).astype(int)
    for order in (0, 75, 97):
        if order:
            estimated, rank, modes, residual = extend(measured[:8000], order)
            np.testing.assert_array_equal(estimated[:8000], measured[:8000])
            s = spectrum(estimated, air, DT)
            extra = dict(rank=rank, modes=modes, relative_fit_residual=residual)
        else:
            s = spectrum(measured[:8000], air[:8000], DT)
            extra = dict(rank=None, modes=None, relative_fit_residual=None)
        ref = actual["s21"][band]
        rel = np.linalg.norm(s["s21"][band]-ref)/np.linalg.norm(ref)
        error = abs(db(s["s21"][slots])-db(actual["s21"][slots]))
        yield dict(case=name, upper_GHz=high, order=order, **extra, relative_l2=rel,
                   maximum_notch_difference_dB=error.max(), peak_power=power(s)[band].max())


def report(folder):
    with np.load(folder/"reference.npz", allow_pickle=False) as data:
        for name, (_, _, high) in CASES.items():
            yield from compare(name, data[name], data["air" if name=="empty" else "air_load"], high)
        yield from compare("horizontal", data["horizontal"], data["air"], 26.)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = list(report(args.results))
    for r in rows:
        print(r["case"], r["order"], f'{r["relative_l2"]:.6%}',
              f'{r["maximum_notch_difference_dB"]:.4f} dB', f'{r["peak_power"]:.6f}')
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
