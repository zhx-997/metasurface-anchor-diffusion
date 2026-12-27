import argparse
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from scipy.constants import c, epsilon_0
from scipy.signal import find_peaks

from .fdtd import Grid, Solver
from .geometry import REFERENCE
from .response import spectrum, window
from .termination import Terminated


def solve(g, air, folder, frequency):
    # 单频求解。用 GPU 逐步累加和每 32 步导出到 CPU 独立积分两种方法核对。
    solver = Solver(g, (frequency,))
    trace = solver.run(REFERENCE, "y", snapshots=True)
    history = solver.history.get()
    t = np.arange(g.steps) * g.dt
    weights = np.exp(-2j*np.pi*frequency*1e9*t)*window(g.steps)
    subsample = weights[solver.group-1::solver.group]
    coarse = solver.group*np.einsum("i,ijkl->jkl", subsample, history)
    full = solver.field.get()[0]
    deviation = np.linalg.norm(full-coarse)/np.linalg.norm(full)
    if deviation > 1e-3:
        raise ArithmeticError(f"Field transforms disagree by {deviation}")
    field = full[::-1].transpose(0, 2, 1)/(weights @ air[:, 0])
    s = spectrum(trace, air, g.dt)
    f = s["ghz"]
    m = np.sqrt(g.sample_er*(1 - 1j*g.sample_loss*g.loss_ghz/f))
    back = (g.nz - 1 - g.pml - 7 - g.sheet)*g.dx
    electric = s["s21"]*np.exp(2j*np.pi*f*1e9/c*(m-1)*back)
    db = 20*np.log10(abs(electric))
    peaks, _ = find_peaks(-db, prominence=3)
    print(folder.name, frequency, "GHz", "field agreement", float(deviation),
          list(zip(f[peaks].round(3).tolist(), db[peaks].round(3).tolist())), flush=True)
    name = folder/f"{frequency:g}.npz"
    with name.open("xb") as stream:
        np.savez_compressed(stream, **asdict(g), trace=trace, frequency=frequency,
                            field=field, deviation=deviation, electric=electric, **s)


def run(source, out):
    with np.load(source/"air.npz", allow_pickle=False) as data:
        g = Terminated(**{key: data[key].item() for key in asdict(Grid())})
        air = data["trace"]
    if g.sample_er != 2.5 or g.sample_loss != .1 or g.sample_mm != 3.048:
        raise ValueError("Expected Figure 6.4 material")
    for label in ("loss_tangent", "conductivity"):
        dest = out/label
        dest.mkdir(parents=True, exist_ok=True)
        for freq in (10.8, 19.16):
            if label == "loss_tangent":
                tangent = .1*freq/g.loss_ghz
            else:
                tangent = .1/(2*np.pi*g.loss_ghz*1e9*epsilon_0*g.sample_er)
            solve(replace(g, sample_loss=tangent), air, dest, freq)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.source, args.out)
