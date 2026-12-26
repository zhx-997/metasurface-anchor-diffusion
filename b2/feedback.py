import math

import numpy as np
import torch

from .generator import step_mean


class RewardHistory:
    """ARMed 历史校准和同一锚点内的相对优势。跨更新保留历史。"""

    def __init__(self):
        self.threshold = None
        self.values = np.empty(0, dtype=np.float64)

    def advantages(self, errors):
        if errors.shape != (64, 4) or not np.isfinite(errors).all() or (errors < 0).any():
            raise ValueError("Expected four valid RCWA errors per anchor")
        r = 1 / (1 + errors.astype(np.float64))
        if self.threshold is None:
            self.threshold = float(np.median(r))
        accepted = r[r > .8 * self.threshold]
        self.values = np.concatenate((self.values, accepted))[-2000:]
        shift = np.clip(np.median(self.values) - self.threshold, -.01, .01)
        self.threshold = float(np.clip(self.threshold + shift, 0., .995))
        u = np.clip((r - self.threshold) / (1 - self.threshold + 1e-8), -1, 1)
        scores = .5 * (1 + np.tanh(np.where(u >= 0, 5., 2.) * u))
        centered = scores - scores.mean(axis=1, keepdims=True)
        std = scores.std(axis=1, keepdims=True)
        advantage = np.divide(centered, std, out=np.zeros_like(scores), where=std > 1e-7)
        if not (advantage > 0).any():
            raise ArithmeticError("No positive group advantages")
        return advantage.clip(min=0)


def log_probability(mean, action):
    distribution = torch.distributions.Normal(mean, .04, validate_args=False)
    return distribution.log_prob(action).flatten(1).double().sum(1)


@torch.no_grad()
def sample(net, start, condition, seed):
    if net.training or start.shape != (64, 2, 64, 64):
        raise ValueError("Expected 64 anchors and an evaluation-mode generator")
    rng = torch.Generator(device=start.device).manual_seed(seed)
    x = start.repeat_interleave(4, 0)
    states = [x + .5 * torch.randn(x.shape, device=x.device, generator=rng)]
    old = []
    rng.manual_seed(seed + 1000)
    for step in range(2):
        mean = torch.cat([step_mean(net, part, condition, step) for part in states[-1].split(4)])
        action = mean + .04 * torch.randn(mean.shape, device=x.device, generator=rng)
        old.append(log_probability(mean, action))
        states.append(action)
    return states, old


def policy_backward(net, condition, states, old, advantage):
    """按两步动作的联合对数概率累积策略梯度，调用方再叠加监督梯度。"""
    if net.training or any(p.requires_grad for p in net.net.map_label.parameters()):
        raise ValueError("Use eval mode and freeze map_label for the policy update")
    if advantage.shape != (64, 4) or not np.isfinite(advantage).all():
        raise ValueError("Expected a 64 by 4 advantage matrix")
    weights = torch.as_tensor(advantage, dtype=torch.float32, device=condition.device).flatten()
    for step in range(2):
        for i in range(0, 256, 4):
            group = slice(i, i + 4)
            mean = step_mean(net, states[step][group], condition, step)
            current = log_probability(mean, states[step + 1][group])
            change = current - old[step][group]
            if not torch.isfinite(change).all() or change.detach().abs().max() > .01:
                raise ArithmeticError("Policy replay differs from the sampled policy")
            ratio = change.exp()
            gain = torch.minimum(ratio, ratio.clamp(.8, 1.2)) * weights[group]
            loss = -(.8 ** (1 - step)) * gain.sum() / (2 * 256 * math.sqrt(mean[0].numel()))
            loss.backward()
