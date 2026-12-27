import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.constants import c
from scipy.signal import find_peaks

from .fdtd import Grid, Solver, edges
from .geometry import REFERENCE
from .response import spectrum, window


def slab(g, result):
    """Normal-incidence slab, with the propagation in the air reference removed."""
    f = result["ghz"]
    index = np.sqrt(g.substrate_er*(1 - 1j*g.substrate_loss*g.loss_ghz/f))
    k = 2*np.pi*f*1e9/c
    length = g.substrate_mm*1e-3
    r = (1-index)/(1+index)
    roundtrip = np.exp(-2j*k*index*length)
    phase = np.exp(-2j*k*(g.sheet-g.pml-7)*g.dx)
    s11 = phase*r*(1-roundtrip)/(1-r**2*roundtrip)
    s21 = (1-r*r)*np.exp(-1j*k*(index-1)*length)/(1-r**2*roundtrip)
    delta = [float(np.max(abs(result[key]-ref))) for key, ref in (("s11", s11), ("s21", s21))]
    print("Slab complex errors", delta, flush=True)
    if max(delta) > .003:
        raise ArithmeticError("Slab calibration exceeded 0.003")


def describe(s):
    levels = 20*np.log10(abs(s["s21"]))
    peaks, _ = find_peaks(-levels, prominence=1.)
    power = sum(abs(s[key])**2 for key in ("s11", "s21", "cross11", "cross21"))
    resonances = [(round(float(s["ghz"][i]), 3), round(float(levels[i]), 2)) for i in peaks]
    print("minima", resonances[:12], "max power", round(float(power.max()), 6),
          "max cross", "%.3g" % max(abs(s["cross11"]).max(), abs(s["cross21"]).max()), flush=True)


def run(g, out, pols, calibration=None, probes=()):
    out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    solver = Solver(g, probes)
    if calibration is None:
        air = solver.run(empty=True)
    else:
        with np.load(calibration/"air.npz", allow_pickle=False) as ref:
            source = Grid(**{key: ref[key].item() for key in asdict(g)})
            if (g.dx, g.dt, g.nz, g.pml, g.steps) != (source.dx, source.dt, source.nz, source.pml, source.steps):
                raise ValueError("Reference plane geometry or time grid differs")
            air = ref["trace"]
    print("Air", g, "nz", g.nz, "s", round(perf_counter()-start, 2), flush=True)
    np.savez_compressed(out/"air.npz", **asdict(g), trace=air)
    if not g.sample_mm:
        blank = solver.run()
        check = spectrum(blank, air, g.dt)
        np.savez_compressed(out/"slab.npz", trace=blank, **check)
        slab(g, check)
    for pol in pols:
        tick = perf_counter()
        trace = solver.run(REFERENCE, pol)
        print(pol, "s", round(perf_counter()-tick, 2), flush=True)
        s = spectrum(trace, air, g.dt)
        np.savez_compressed(out/f"{pol}.npz", trace=trace, code=REFERENCE, **s)
        if probes:
            raw = solver.field.get()
            metal = edges(REFERENCE, g.n, pol)
            for i in (0, 1):
                if np.any(raw[:, i, (metal & (1 << i)) != 0]):
                    raise ArithmeticError("Nonzero tangential field in conductor")
            t = g.dt*np.arange(g.steps)
            phase = np.exp(-2j*np.pi*np.outer(np.array(probes)*1e9, t))
            ref = phase @ (window(g.steps)*air[:, 0])
            field = raw/ref[:, None, None, None]
            if pol == "y":
                field = field[:, ::-1].transpose(0, 1, 3, 2)
            np.savez_compressed(out/f"field_{pol}.npz", ghz=probes, tangential=field)
        for n in [g.steps//2, g.steps]:
            print("steps", n, end=" ")
            describe(spectrum(trace[:n], air[:n], g.dt))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--pol", choices=("x", "y", "xy"), default="xy")
    p.add_argument("--n", type=int, default=120)
    p.add_argument("--gap", type=int, default=90)
    p.add_argument("--pml", type=int, default=16)
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--air", type=Path)
    p.add_argument("--substrate", type=float, default=.254)
    p.add_argument("--loss-ghz", type=float, default=15.)
    p.add_argument("--probes", type=float, nargs="+", default=())
    p.add_argument("--load", type=float)
    p.add_argument("--loss", type=float, default=0.)
    args = p.parse_args()
    settings = Grid(n=args.n, gap=args.gap, pml=args.pml, steps=args.steps,
                    substrate_mm=args.substrate, loss_ghz=args.loss_ghz,
                    sample_mm=3.048 if args.load is not None else 0.,
                    sample_er=1. if args.load is None else args.load, sample_loss=args.loss)
    run(settings, args.output, args.pol, args.air, tuple(args.probes))
