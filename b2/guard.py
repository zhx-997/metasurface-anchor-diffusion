import math

import numpy as np
import torch
from scipy.fft import fftfreq
from scipy.interpolate import interp1d

from .budget import shortlist


FLIPS = (0, 1, 2, 4, 8, 16, 32)
HEIGHT = (0, -1, 1, -2, 2, -4, 4, -8, 8)


def three(prediction, condition):
    """保留第一步预测第一名，再按两步合并排名补足三个不同的锚点。"""
    selected = [tuple(shortlist(prediction, condition, 1, 1)[0])]
    for step, slot in shortlist(prediction, condition):
        if slot not in [k for _, k in selected]:
            selected.append((step, slot))
            if len(selected) == 3:
                return np.asarray(selected)
    raise ValueError("Insufficient distinct anchors")


class SplitStep:
    """周期 2.86 μm，二氧化硅，法向入射。近似传播用于提案和训练。"""

    def __init__(self, wave_um, material_table, device, dtype=torch.float32):
        table = np.loadtxt(material_table)
        index = interp1d(table[:,0], table[:,1]+1j*table[:,2], kind="cubic", bounds_error=True)
        optical = complex(index(float(wave_um)))
        if abs(optical.imag) > 1.e-8 or dtype not in (torch.float32, torch.float64):
            raise ValueError("Expected transparent silica and a real grid")
        self.wave = float(wave_um)
        k = 2*math.pi/self.wave
        n = optical.real
        ref = (n+1)/2
        axis = (2*np.pi*fftfreq(64, d=2.86/64))**2
        k2 = torch.as_tensor(np.add.outer(axis,axis), device=device, dtype=dtype)
        z2 = (k*ref)**2-k2
        self.normal = torch.complex(z2.clamp_min(0).sqrt(), (-z2).clamp_min(0).sqrt())
        self.flux = (1-k2/k**2).clamp_min(0).sqrt()
        self.transmission = 4*n/(n+1)**2
        self.phase0 = k*(1-ref)
        self.contrast = k*(n-1)
        self.orders = torch.arange(-3,4,device=device)

    def __call__(self, image, height):
        if image.shape != (len(height),64,64) or height.ndim != 1:
            raise ValueError("One 64 by 64 grid per scalar height")
        if image.dtype != self.flux.dtype or height.dtype != image.dtype:
            raise TypeError("Unexpected grid precision")
        dz = height[:,None,None]/30
        phase = torch.exp(1j*dz*(self.phase0+self.contrast*image))
        half = torch.exp(.5j*dz*self.normal)
        whole = half.square()
        field = half[:,:1,:1]
        for _ in range(29):
            field = torch.fft.ifft2(torch.fft.fft2(field*phase)*whole)
        field = torch.fft.fft2(field*phase,norm="forward")*half
        flux = self.flux*field.abs().square()
        powers = flux[:,self.orders[:,None],self.orders].reshape(len(height),49)
        return powers/flux.sum((1,2))[:,None]*self.transmission


def derivatives(optics, x, h):
    # 每个副本只求一个衍射级次的导数。
    with torch.enable_grad():
        inputs = x.detach().repeat(49,1,1).requires_grad_(True)
        powers = optics(inputs,h.expand(49))
        gradient, = torch.autograd.grad(powers.diagonal().sum(),inputs)
    if not torch.isfinite(gradient).all():
        raise ArithmeticError("Invalid optical derivative")
    return powers[:1].detach(), gradient.flatten(1).T.contiguous()


def order_pixels(x, residual, jacobian):
    # 仅允许翻转周期边界上的像素，同一提案中排除材料相反的紧邻像素。
    base = x.flatten()
    boundary = torch.stack([x != x.roll(s,d) for d in (-1,-2) for s in (-1,1)]).any(0)
    edge, = torch.where(boundary.flatten())
    if len(edge) < max(FLIPS):
        raise ArithmeticError("Insufficient boundary pixels")
    ids = torch.arange(4096,device=x.device).reshape(64,64)
    adjacent = torch.stack([ids.roll(s,d).flatten()[edge] for d in (0,1) for s in (-1,1)],1)
    reverse = torch.full_like(base,-1,dtype=torch.long)
    reverse[edge] = torch.arange(len(edge),device=x.device)
    blocked = torch.where(base[adjacent]!=base[edge,None],adjacent,edge[:,None])
    blocked = reverse[torch.cat((edge[:,None],blocked),1)]
    if (blocked<0).any():
        raise ArithmeticError("Missing periodic neighbor")
    step = jacobian[edge]*(1.-2.*base[edge,None])
    valid = torch.ones((len(residual),len(edge)),device=x.device,dtype=torch.bool)
    positions = []
    for _ in range(max(FLIPS)):
        error = (residual[:,None,:]+step[None,:,:]).abs_().sum(-1)
        value, choice = error.masked_fill_(~valid,torch.inf).min(1)
        if not torch.isfinite(value).all():
            raise ArithmeticError("No independent move available")
        positions.append(edge[choice])
        valid.scatter_(1,blocked[choice],False)
        residual = residual+step[choice]
    return torch.stack(positions,1)


@torch.no_grad()
def propose(optics, image, height, power, target, used):
    base, jac = derivatives(optics,image,height)
    levels = height+height.new_tensor(HEIGHT)*(.5/128)
    q = len(levels)
    p = optics(image.expand(q,-1,-1),levels)
    residual = (power[0]-target)[None]+(p-base)
    residual[0] = power[0]-target
    picks = order_pixels(image,residual,jac)
    rank = torch.full((q,4096),4096,device=image.device,dtype=torch.long)
    rank.scatter_(1,picks,torch.arange(max(FLIPS),device=image.device).expand_as(picks))
    change = rank[None] < torch.as_tensor(FLIPS,device=image.device)[:,None,None]
    cells = torch.logical_xor(image.bool(),change.reshape(-1,64,64)).to(image.dtype)
    heights = levels.repeat(len(FLIPS))
    delta = torch.cat((p,optics(cells[q:],heights[q:])))-base
    scores = (power+delta-target).abs().sum(1)/target.sum()
    valid = (heights>=.75)&(heights<=1.25)
    for old_x, old_h in used:
        valid &= ~((old_x==cells).all((-1,-2)) & (old_h==heights))
    if not torch.isfinite(scores).all() or not valid.any():
        raise ArithmeticError("Invalid or exhausted proposals")
    k = scores.masked_fill(~valid,torch.inf).argmin()
    return cells[k][None], heights[k][None], int(k)


@torch.no_grad()
def refine(image, height, power, condition, optics, solve):
    """接收三张已求解图案，新增十次单结构严格求解。"""
    if image.shape!=(3,64,64) or height.shape!=(3,) or power.shape!=(3,49) or condition.shape!=(50,):
        raise ValueError("Expect three complete B2 designs")
    if not torch.all((image==0)|(image==1)) or not torch.all((height>=.75)&(height<=1.25)):
        raise ValueError("Invalid starting designs")
    target = condition[:49]
    if abs(optics.wave-float(condition[-1])) > 1.e-7 or target.min()<0 or target.sum()<=0:
        raise ValueError("Invalid target or wavelength")

    def errors(p):
        if not torch.isfinite(p).all() or p.min()<0 or p.shape[1:]!=(49,):
            raise ArithmeticError("Invalid RCWA response")
        return (p.double()-target.double()).abs().sum(1)/target.double().sum()

    err = errors(power)
    parent = int(err.argmin())
    used = [(image[parent:parent+1],height[parent:parent+1])]
    moves = []
    for _ in range(10):
        pos = slice(parent,parent+1)
        x,h,k = propose(optics,image[pos],height[pos],power[pos],target,used)
        used.append((x,h))
        p = solve(x,h,condition[-1])
        if p.shape != (1,49):
            raise ValueError("Expected one strict solve")
        moves.append((parent,k))
        image = torch.cat((image,x))
        height = torch.cat((height,h))
        power = torch.cat((power,p))
        err = torch.cat((err,errors(p)))
        if err[-1] < err[parent]:
            parent = len(err)-1
    return dict(winner=parent, image=image, height=height, power=power, errors=err, moves=moves)
