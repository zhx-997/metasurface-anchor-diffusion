from dataclasses import dataclass
import os
from pathlib import Path

if os.name == "nt" and "NVRTC_BIN" in os.environ:
    _nvrtc = os.add_dll_directory(os.environ["NVRTC_BIN"])

import cupy as cp
import numpy as np
from scipy.constants import c

from .geometry import PERIOD_MM, expand
from .response import window


@dataclass(frozen=True)
class Grid:
    pml_shift = .0002
    n: int = 120
    gap: int = 90
    pml: int = 16
    steps: int = 60000
    sample_mm: float = 0.
    sample_er: float = 1.
    sample_loss: float = 0.
    substrate_mm: float = .254
    substrate_er: float = 2.20
    substrate_loss: float = .0009
    loss_ghz: float = 15.

    @property
    def dx(self):
        return PERIOD_MM * 1e-3 / self.n

    @property
    def dt(self):
        return 95.876e-15 * (120 / self.n)

    @property
    def sheet(self):
        return self.pml + self.gap + int(np.ceil(self.sample_mm * self.n / PERIOD_MM))

    @property
    def nz(self):
        back = int(np.ceil(self.substrate_mm * self.n / PERIOD_MM))
        return self.sheet + back + self.gap + self.pml + 1

    def layers(self):
        return ((-1, self.sample_mm, self.sample_er, self.sample_loss),
                (1, self.substrate_mm, self.substrate_er, self.substrate_loss))

    def __post_init__(self):
        if self.n % 30 or self.n < 30 or self.steps < 32 or self.steps % 32:
            raise ValueError("Grid must align with the fragments, time steps come in groups of 32")
        if self.gap < 10 or self.pml < 4 or not 0 < c*self.dt/self.dx < 1/np.sqrt(3):
            raise ValueError("Invalid air buffer, CPML or Courant number")
        if not np.isfinite(list(vars(self).values())).all() or min(vars(self).values()) < 0:
            raise ValueError("Invalid grid")
        if min(self.sample_er, self.substrate_er) < 1 or self.loss_ghz <= 0:
            raise ValueError("Expected passive, nondispersive dielectrics with positive loss reference")


def absorber(g, offset):
    # CPML only along z. The derivative and its history are staggered by half a cell.
    z = np.arange(g.nz) + offset
    depth = np.clip(1 - np.minimum(z, g.nz - 1 - z) / g.pml, 0, 1)
    kappa = 1 + 4 * depth**3
    sigma = -2 * np.log(1e-8) * c * g.dt / (g.pml * g.dx) * depth**3
    alpha = g.pml_shift * (1 - depth)
    b = np.exp(-sigma/kappa - alpha)
    a = (b - 1)*sigma / (kappa*(sigma + alpha*kappa))
    return np.column_stack((b, a, 1/kappa))


def materials(g, empty):
    # Assign tangential E to plane k and normal E to k+1/2.
    def electric_coeff(offset):
        centers = np.arange(g.nz) + offset - g.sheet
        er, loss = np.ones(g.nz), np.zeros(g.nz)
        if not empty:
            for sign, mm, eps, tangent in g.layers():
                z = centers * sign
                weight = np.maximum(0, np.minimum(z+.5, mm*1e-3/g.dx) - np.maximum(z-.5, 0))
                er += (eps-1)*weight
                loss += np.pi * g.loss_ghz * 1e9 * g.dt * eps * tangent * weight
        return (er-loss)/(er+loss), (c*g.dt/g.dx)/(er+loss)

    return np.column_stack((*electric_coeff(0.), *electric_coeff(.5), absorber(g, 0.)))


def edges(code, n, pol):
    if pol not in ("x", "y"):
        raise ValueError("Unknown electric-field direction")
    if code is None:
        return np.zeros((n, n), dtype=np.uint8)
    metal = expand(code)
    if metal.shape != (30, 30):
        raise ValueError("Expected a single pattern")
    if pol == "y":
        metal = metal.T
    face = np.repeat(np.repeat(metal.astype(np.uint8), n//30, axis=0), n//30, axis=1)
    ex = face | np.roll(face, 1, axis=0)
    ey = face | np.roll(face, 1, axis=1)
    return ex + 2*ey


class Solver:
    def __init__(self, g, probes=()):
        self.grid = g
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.group = 32
        module = cp.RawModule(code=Path(__file__).with_name("yee.cu").read_text(encoding="utf-8"),
                              options=("--std=c++14", f"-DFSS_N={g.n}", f"-DFSS_P={g.pml}"))
        self.h_step = module.get_function("magnetic")
        self.e_step = module.get_function("electric")
        self.advance = module.get_function("advance")
        self.probe = module.get_function("tangential")
        self.blocks = ((g.n*g.n+255)//256, g.nz-1)
        t = g.dt*np.arange(g.steps)
        u = np.sqrt(2)*np.pi*15e9*t - 6
        with self.stream:
            if probes:
                phase = np.exp(-2j*np.pi*np.outer(np.asarray(probes)*1e9, t))*window(g.steps)
                self.phase = cp.asarray(phase)
            self.field = cp.zeros((len(probes), 2, g.n, g.n), dtype=cp.complex128)
            self.pulse = cp.asarray(-u*np.exp(-u*u), dtype=cp.float32)
            self.h = cp.zeros((3, g.nz, g.n, g.n), dtype=cp.float32)
            self.e = cp.zeros_like(self.h)
            self.mem_h = cp.zeros((4, g.pml, g.n, g.n), dtype=cp.float32)
            self.mem_e = cp.zeros_like(self.mem_h)
            self.pe = cp.zeros((g.nz, 7), dtype=cp.float32)
            self.ph = cp.asarray(absorber(g, .5), dtype=cp.float32)
            self.pec = cp.zeros((g.n, g.n), dtype=cp.uint8)
            self.start = cp.zeros(1, dtype=cp.int32)
            self.data = cp.empty((g.steps, 4, (g.n*g.n+31)//32), dtype=cp.float32)
            self.stream.synchronize()
            self.stream.begin_capture()
            for j in range(self.group):
                self.h_step(self.blocks, (256,), (self.e, self.h, self.ph, self.mem_h,
                                                  np.int32(g.nz), np.float32(c*g.dt/g.dx)))
                self.e_step(self.blocks, (256,), (self.e, self.h, self.pe, self.mem_e, np.int32(g.nz),
                                                  np.int32(g.sheet), self.pec, self.pulse, self.start,
                                                  np.int32(j), self.data))
                if probes:
                    self.probe((self.blocks[0], len(probes), 2), (256,),
                               (self.e, np.int32(g.nz), np.int32(g.sheet), self.start,
                                np.int32(j), self.phase, self.field, np.int32(g.steps)))
            self.advance((1,), (1,), (self.start, np.int32(self.group)))
            self.graph = self.stream.end_capture()

    def run(self, code=None, pol="x", empty=False, snapshots=False):
        g = self.grid
        if empty and code is not None:
            raise ValueError("The reference must have no metal")
        with self.stream:
            self.pe.set(materials(g, empty).astype(np.float32))
            self.pec.set(np.ascontiguousarray(edges(code, g.n, pol)))
            if snapshots:
                self.history = cp.empty((g.steps//self.group, 2, g.n, g.n), dtype=cp.float32)
            for array in (self.h, self.e, self.mem_h, self.mem_e, self.start, self.field):
                array.fill(0)
            for i in range(g.steps//self.group):
                self.graph.launch(self.stream)
                if snapshots:
                    self.history[i] = self.e[:2, g.sheet]
                if i % 8 == 7:
                    self.stream.synchronize()
            self.stream.synchronize()
            steps = self.start.get().item()
            if steps != g.steps:
                raise ArithmeticError(f"Only {steps} time steps, expected {g.steps}")
            trace = np.empty((steps, 4), dtype=np.float64)
            for i in range(0, steps, 8000):
                part = self.data[i:i+8000].get()
                if not np.isfinite(part).all():
                    step = i + np.flatnonzero(~np.isfinite(part).all(axis=(1, 2)))[0]
                    raise ArithmeticError(f"Nonfinite FDTD solution at step {step}")
                trace[i:i+len(part)] = part.sum(axis=2, dtype=np.float64) / (g.n*g.n)
        return trace
