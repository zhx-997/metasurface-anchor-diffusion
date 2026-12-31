import torch
from torch import nn
from torchvision.ops import sigmoid_focal_loss
from diffusion.edm_networks import SongUNet


class Generator(nn.Module):
    """两通道结构残差和一个几何匹配分数，共用条件去噪网络。"""

    def __init__(self):
        super().__init__()
        self.net = SongUNet(img_resolution=64, in_channels=2, out_channels=2, label_dim=50,
                            model_channels=128, num_blocks=4, dropout=0., label_dropout=0.)
        self.classifier = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1))
        self.net.dec["64x64_aux_conv"].register_forward_pre_hook(self._pool)

    def _pool(self, module, inputs):
        self.pooled = inputs[0].mean((-2, -1), dtype=torch.float32)

    def forward(self, state, sigma, condition):
        s = sigma.reshape(-1, 1, 1, 1).float()
        x = (state / (s.square() + .25).sqrt()).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            delta = self.net(x, s.flatten().log() / 4, condition)
        logits = self.classifier(self.pooled).flatten()
        self.pooled = None
        return state.float() + delta.float(), logits


@torch.no_grad()
def training_input(net, start, condition, seed, mixture=0.):
    """在 0.25 档混合直接加噪与实际第一步的中间状态。"""
    if not 0. <= mixture <= 1.:
        raise ValueError("mixture must be in [0, 1]")
    rng = torch.Generator(device=start.device).manual_seed(seed)
    sigma = torch.randint(1, 5, (1,), device=start.device, generator=rng).float() * .125
    eps = torch.randn(start.shape, device=start.device, generator=rng)
    direct = start + sigma * eps
    if mixture == 0. or sigma.item() != .25:
        return direct, sigma
    # 两条路径共用噪声。额外预测只构造输入，训练仍只反传当前监督损失。
    first = start + .5 * eps
    mid = torch.cat([step_mean(net, part, condition, 0) for part in first.split(8)])
    return torch.lerp(direct, mid, mixture), sigma


def supervised_backward(net, start, condition, slot, aligned, height_um, seed, factor=1., *, mixture=0.):
    """一次监督更新的梯度。调用方在全部分批前清空梯度，完成后统一更新。"""
    if start.shape != (64, 2, 64, 64) or condition.shape != (50,) or slot not in range(64):
        raise ValueError("Expected one condition, one match and all 64 anchors")
    noisy, sigma = training_input(net, start, condition, seed, mixture)
    mask = (torch.arange(64, device=start.device) == slot).float()
    losses = []
    for chunk, labels in zip(noisy.split(8), mask.split(8), strict=True):
        pred, logits = net(chunk, sigma, condition.expand(len(chunk), -1))
        image = (pred[:, 0] - aligned).square().mean((1, 2))
        height = (pred[:, 1].mean((1, 2)) - height_um / 1.25).square()
        focal = sigmoid_focal_loss(logits, labels, alpha=.25, gamma=2., reduction="sum") / 64
        parts = torch.stack(((image * labels).sum(), (height * labels).sum(), focal))
        (factor * parts.sum()).backward()
        losses.append(parts.detach())
    return torch.stack(losses).sum(0)


def step_mean(net, state, condition, step):
    sigma = state.new_tensor([(.5, .25)[step]])
    clean, _ = net(state, sigma, condition.expand(len(state), -1))
    return .5 * (state + clean) if step == 0 else clean


@torch.no_grad()
def generate(net, start, condition, seed):
    """每个锚点产生一个候选。第二步接收第一步更新后的状态。"""
    if net.training or start.shape != (64, 2, 64, 64) or condition.shape != (50,):
        raise ValueError("Expected eval mode, all anchors and a single B2 condition")
    rng = torch.Generator(device=start.device).manual_seed(seed)
    x = start + .5 * torch.randn(start.shape, device=start.device, generator=rng)
    for step in range(2):
        x = torch.cat([step_mean(net, part, condition, step) for part in x.split(16)])
    return x


def decode(x):
    if not torch.isfinite(x).all():
        raise FloatingPointError("Nonfinite candidate")
    return (x[:, 0] >= .5).float(), (1.25 * x[:, 1].mean((-2, -1))).clamp(.75, 1.25)
