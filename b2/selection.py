from pathlib import Path

import numpy as np
import torch
from torch import nn
from data import material
from data.data_config import cfg_b2
from evaluation.diffraction_measurement import torcwa_simulation


# 材料模块在导入时单独保存项目目录，生成器也会间接导入该模块。
material.PROJECT_DIR = str(Path(material.__file__).resolve().parents[1])


def features(image, height, wave):
    f = torch.fft.fft2(image, norm="forward")
    idx = torch.arange(-3, 4, device=image.device)
    a = f[:, idx[:, None], idx]
    parts = [a.abs().flatten(1), height[:, None], wave[:, None], (height / wave)[:, None]]
    # 两个双谱切片中，周期平移引入的相位因子相消。
    for dy, dx in ((1, 0), (0, 1)):
        b = f[:, (idx - dy)[:, None], idx - dx]
        product = a * b.conj() * f[:, dy, dx, None, None].conj()
        parts.extend([product.real.flatten(1), product.imag.flatten(1)])
    return torch.cat(parts, dim=1)


class Selector(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.mlp = nn.Sequential(nn.Linear(248, 128), nn.SiLU(), nn.Linear(128, 96),
                                 nn.SiLU(), nn.Linear(96, 49))

    def forward(self, image, height, wavelength):
        x = features(image, height, wavelength.expand(len(image)))
        amplitude = self.mlp((x - self.mean) / self.std)
        return amplitude.clamp_min(0).square()


@torch.no_grad()
def solve(image, height, wavelength):
    if image.shape != (len(height), 64, 64) or not ((image == 0) | (image == 1)).all():
        raise ValueError("Expected binary cells and one height per cell")
    if not ((height >= .75) & (height <= 1.25)).all():
        raise ValueError("Height outside the B2 range")
    powers = []
    for cell, h in zip(image, height, strict=True):
        settings = dict(periodicity=cfg_b2.periodicity, h=h, lam=wavelength, tet=0.,
                        substrate=cfg_b2.substrate, structure=cfg_b2.structure)
        result = torcwa_simulation(settings, cell, cfg_b2.rcwa_orders,
                                   validity_guard=True, project=False)
        if result is None:
            raise ArithmeticError("RCWA energy check failed")
        powers.append(result["Tte"][6:13, 6:13].flatten())
    return torch.stack(powers)


def errors(power, condition):
    target = condition[:49].double()
    if (not torch.isfinite(power).all() or not torch.isfinite(condition).all()
            or target.sum() <= 0 or (target < 0).any()):
        raise ValueError("Invalid target or power")
    return (power.double() - target).abs().sum(1) / target.sum()


@torch.no_grad()
def select(selector, image, height, condition):
    if len(image) != 64 or condition.shape != (50,):
        raise ValueError("Expected 64 structures and one B2 condition")
    predicted = selector(image, height, condition[-1])
    keep = errors(predicted, condition).argsort(stable=True)[:13]
    actual = solve(image[keep], height[keep], condition[-1])
    error = errors(actual, condition)
    best = error.argmin()
    slot = keep[best]
    return int(slot), image[slot], height[slot], actual[best], error[best]


@torch.no_grad()
def select_stages(net, selector, start, condition, seed, material_table=None):
    """共用 13 次 RCWA。提供材料表时采用三张起点和十轮反馈修正。"""
    from .budget import shortlist
    from .generator import predictions, decode

    pairs = [decode(z) for z in predictions(net,start,condition,seed)]
    pred = torch.stack([selector(x,h,condition[-1]) for x,h in pairs]).cpu().numpy()
    goal = condition.cpu().numpy()
    if material_table is None:
        ids = shortlist(pred,goal)
    else:
        from .guard import SplitStep, refine, three
        ids = three(pred,goal)
    idx = tuple(torch.as_tensor(ids.T,device=condition.device))
    image = torch.stack([x for x,_ in pairs])[idx]
    height = torch.stack([h for _,h in pairs])[idx]
    power = solve(image,height,condition[-1])
    if material_table is None:
        err = errors(power,condition)
        return dict(winner=int(err.argmin()),image=image,height=height,power=power,
                    errors=err,starts=ids,moves=[])
    optics = SplitStep(float(condition[-1]),material_table,condition.device,dtype=image.dtype)
    return dict(starts=ids,**refine(image,height,power,condition,optics,solve))


@torch.no_grad()
def select_guided(net, start, condition, seed, material_table, *, source="both"):
    """选择起始库，用目标光谱移动边界，再用 3+10 次 RCWA 复核和修正。"""
    from .generator import predictions, decode
    from .guard import SplitStep, refine
    from .guide import guided_starts

    if source == "anchor":
        if start.shape!=(64,2,64,64) or net is not None:
            raise ValueError("The anchor control uses 64 designs without a network")
        image = (start[:,0]>=.5).float()
        height = start.new_ones(64)
    elif source in ("both","first"):
        states = predictions(net,start,condition,seed,first_only=source=="first")
        image,height = (torch.cat(v) for v in zip(*(decode(z) for z in states),strict=True))
    else:
        raise ValueError("Unknown design source")
    optics = SplitStep(float(condition[-1]),material_table,condition.device,dtype=image.dtype)
    prep = guided_starts(optics,image,height,condition)
    x,h = prep["image"],prep["height"]
    power = solve(x,h,condition[-1])
    result = refine(x,h,power,condition,optics,solve)
    ids = prep["source"][prep["selected"]]
    result["starts"] = torch.stack((ids//64,ids%64),dim=1).cpu().numpy()
    result["proxy_scores"] = prep["scores"]
    return result


@torch.no_grad()
def check_winner():
    """重算 M2 在第一个开发目标上选出的真实结构。"""
    path = Path(__file__).resolve().parents[1] / "results" / "b2.npz"
    with np.load(path, allow_pickle=False) as d:
        i, j = 2, 0
        slot = int(d["best_slot"][i, j])
        bits = np.unpackbits(d["bits"][i, j, slot]).reshape(1, 64, 64)
        image = torch.as_tensor(bits, dtype=torch.float32, device="cuda")
        height = torch.as_tensor(d["height"][i, j, [slot]], device="cuda")
        cond = torch.as_tensor(d["condition"][j], device="cuda")
        ref = d["power"][i, j, slot]
    actual = solve(image, height, cond[-1])
    np.testing.assert_allclose(actual[0].cpu().numpy(), ref, atol=2e-5, rtol=2e-4)
    print(f"M2 target {j}, slot {slot}, height {height.item():.6f} um, "
          f"relative L1 {errors(actual, cond).item():.3%}")


if __name__ == "__main__":
    check_winner()
