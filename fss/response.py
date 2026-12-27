import numpy as np
from scipy.constants import c
from scipy.signal import zoom_fft


def window(n):
    """Keep the incident pulse unchanged. Taper the final third of the ringdown."""
    samples = np.ones(n)
    fade = n // 3
    samples[-fade:] = np.hanning(fade*2)[fade:]
    return samples


def spectrum(trace, air, dt, low=2., high=32., count=3001):
    if trace.shape != air.shape or trace.shape[1:] != (4,):
        raise ValueError("Incompatible reference and sample planes")
    f = np.linspace(low, high, count)
    samples = np.column_stack((air[:, (0, 2)], trace - air * [1, 1, 0, 0]))
    if not np.isfinite(samples).all():
        raise ValueError("Nonfinite time history")
    a, b, rx, ry, tx, ty = zoom_fft(samples.T * window(len(trace)), [low*1e9, high*1e9],
                                    m=count, fs=1/dt, endpoint=True)
    if min(np.abs(a).min(), np.abs(b).min()) <= 1e-5 * np.abs(a).max():
        raise ValueError("Insufficient incident spectrum")
    return dict(ghz=f, s11=rx/a, s21=tx/b, cross11=ry/a, cross21=ty/b)


def outward(s, er, tangent, loss_ghz, distance_m, thickness_m):
    """将样品前表面的总场分解为行波，用互易性求基板侧入射的出射电场比。"""
    f = s["ghz"]
    k = 2*np.pi*f*1e9/c
    n = np.sqrt(er*(1 - 1j*tangent*loss_ghz/f))
    reflection = s["s11"] * np.exp(2j*k*distance_m)
    forward = (1+reflection+(1-reflection)/n)/2
    return s["s21"]*np.exp(1j*k*(n-1)*thickness_m)/(n*forward)


def intensity(field):
    """把两组交错边上的切向电场插值到各小格中心。"""
    x, y = field[..., 0, :, :], field[..., 1, :, :]
    ex = (x + np.roll(x, -1, axis=-2))/2
    ey = (y + np.roll(y, -1, axis=-1))/2
    return abs(ex)**2 + abs(ey)**2
