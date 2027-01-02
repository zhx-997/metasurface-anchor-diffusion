import torch


def optical_error(clean, condition, optics):
    """前向使用二值图案，反向使用直通梯度。光学近似只参与训练。"""
    continuous = clean[:,0]
    pattern = (continuous >= .5).float() + (continuous - continuous.detach())
    h = (clean[:,1].mean((1,2)) * 1.25).clamp(.75,1.25)
    power = optics(pattern,h)
    target = condition[:,:49]
    return (power-target).abs().sum(1)/target.sum(1)


def paired_backward(net, start, noise, condition, image, height_um, *, mode, optics, weight=.03):
    """一个批次内每个起点对应一道题的匹配锚点，两个噪声档分别回传。"""
    batch = len(start)
    if mode not in ("direct","paired","physical"):
        raise ValueError("Unknown training condition")
    if (start.shape != (batch,2,64,64) or noise.shape != start.shape or
            condition.shape != (batch,50) or image.shape != (batch,64,64) or
            height_um.shape != (batch,)):
        raise ValueError("Inconsistent matched batch")
    if (condition[:,:49].sum(1) <= 0).any() or (condition[:,-1] != condition[0,-1]).any():
        raise ValueError("Expected valid conditions at a common wavelength")
    noisy = start + .5*noise
    state = noisy
    data = []
    for i, sigma in enumerate((.5,.25)):
        clean, _ = net(state, state.new_tensor([sigma]), condition)
        geometry = (clean[:,0]-image).square().mean((1,2))
        height = (clean[:,1].mean((1,2))-height_um/1.25).square()
        with torch.set_grad_enabled(mode=="physical"):
            score = optical_error(clean,condition,optics)
        extra = torch.zeros_like(score) if i == 0 else (score-previous).clamp_min(0.)
        loss = geometry + height
        if mode == "physical":
            loss = loss + weight*(score+extra)
        (.5*loss.mean()).backward()
        data.append(torch.stack([a.detach() for a in (geometry,height,score,extra,loss)],dim=1))
        if i == 0:
            previous = score.detach()
            state = start+.25*noise if mode=="direct" else .5*(noisy+clean.detach())
    stats = torch.stack(data)
    if not torch.isfinite(stats).all():
        raise ArithmeticError("Nonfinite loss or forward power")
    return stats
