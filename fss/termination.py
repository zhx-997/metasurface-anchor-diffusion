import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.constants import c

from .fdtd import Grid, Solver
from .geometry import PERIOD_MM, REFERENCE
from .response import spectrum


@dataclass(frozen=True)
class Terminated(Grid):
    """从基板一侧入射。样品介质延伸至吸收层内，移除背面界面。"""

    @property
    def sheet(self):
        return self.pml + self.gap + int(np.ceil(self.substrate_mm*self.n/PERIOD_MM))

    @property
    def nz(self):
        return self.sheet + int(np.ceil(self.sample_mm*self.n/PERIOD_MM)) + self.gap + self.pml + 1

    def layers(self):
        return ((-1, self.substrate_mm, self.substrate_er, self.substrate_loss),
                (1, self.nz*self.dx*1e3, self.sample_er, self.sample_loss))


def validate(g, air, blank):
    result = spectrum(blank, air, g.dt)
    f = result["ghz"]
    k = 2*np.pi*f*1e9/c
    n = np.sqrt(g.substrate_er*(1 - 1j*g.substrate_loss*g.loss_ghz/f))
    m = np.sqrt(g.sample_er*(1 - 1j*g.sample_loss*g.loss_ghz/f))
    l = g.substrate_mm*1e-3
    a, b = (1-n)/(1+n), (n-m)/(n+m)
    w = np.exp(-2j*k*n*l)
    front = (g.sheet - g.pml - 7)*g.dx - l
    back = (g.nz - 1 - g.pml - 7 - g.sheet)*g.dx
    r = np.exp(-2j*k*front)*(a+b*w)/(1+a*b*w)
    t = (1+a)*(1+b)*np.exp(-1j*k*((n-1)*l + (m-1)*back))/(1+a*b*w)
    errors = [np.abs(result["s11"]-r).max(), np.abs(result["s21"]-t).max()]
    print("Fresnel deviations", [float(v) for v in errors], flush=True)
    if max(errors) > .003:
        raise ArithmeticError("Substrate on terminated sample failed Fresnel check")


def run(source, out):
    out.mkdir(parents=True, exist_ok=False)
    with np.load(source/"air.npz", allow_pickle=False) as ref:
        g = Terminated(**{key: ref[key].item() for key in asdict(Grid())})
        air = ref["trace"]
    if g.nz != Grid(**asdict(g)).nz or g.sample_mm <= 0:
        raise ValueError("Reference grid does not match")
    solver = Solver(g)
    blank = solver.run()
    np.savez_compressed(out/"slab.npz", **asdict(g), trace=blank)
    validate(g, air, blank)
    trace = solver.run(REFERENCE, "y")
    s = spectrum(trace, air, g.dt)
    f = s["ghz"]
    m = np.sqrt(g.sample_er*(1 - 1j*g.sample_loss*g.loss_ghz/f))
    back = (g.nz - 1 - g.pml - 7 - g.sheet)*g.dx
    electric = s["s21"]*np.exp(2j*np.pi*f*1e9/c*(m-1)*back)
    np.savez_compressed(out/"y.npz", code=REFERENCE, trace=trace, electric=electric, **s)
    print("Completed", out.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.source, args.out)
