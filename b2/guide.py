import torch


def error(optics, patterns, heights, target):
    response = torch.cat([optics(x,h) for x,h in zip(patterns.split(64),heights.split(64),strict=True)])
    distance = (response-target).abs().sum(1)/target.sum()
    if not torch.isfinite(distance).all():
        raise ArithmeticError("Invalid proposal spectrum")
    return distance


@torch.no_grad()
def guided_starts(optics, image, height, condition):
    """在正式求解前，用目标功率移动边界并选出三个不同来源的起点。"""
    if image.shape not in ((64,64,64),(128,64,64)) or height.shape!=(len(image),):
        raise ValueError("Expected 64 anchors or two sets of 64 designs")
    if not ((image==0)|(image==1)).all() or not ((height>=.75)&(height<=1.25)).all():
        raise ValueError("Invalid binary pattern or height")
    target = condition[:49]
    if condition.shape!=(50,) or target.min()<0 or target.sum()<=0:
        raise ValueError("Invalid optical condition")
    if abs(optics.wave-float(condition[-1]))>1.e-7:
        raise ValueError("Wavelength mismatch")
    # 同一版图既考虑原高度，也考虑 0.75–1.25 μm 的网格。
    n = len(image)
    grid = torch.linspace(.75,1.25,9,device=image.device,dtype=image.dtype)
    levels = torch.cat((height[:,None],grid.expand(n,-1)),dim=1)
    scores = error(optics,image.repeat_interleave(10,0),levels.flatten(),target).reshape(n,10)
    cost, index = scores.min(1)
    h = levels.gather(1,index[:,None]).flatten()
    # 每个锚点最多留下一个阶段，平分时保留第一步。
    best, stage = cost.reshape(-1,64).min(0)
    ids = best.argsort(stable=True)[:8]
    source = ids+64*stage[ids]
    x,h = image[source],h[source]
    trace = [cost[source]]
    y = torch.arange(64,device=x.device)
    parity = ((y[:,None]+y[None,:])%2).bool()
    sizes = x.new_tensor([0,8,24,48,96],dtype=torch.long)
    dz = h.new_tensor([0.,-.03125,.03125,-.0625,.0625])
    rows = torch.arange(len(x),device=x.device)
    for t in range(12):
        with torch.enable_grad():
            variable = x.detach().requires_grad_(True)
            loss = error(optics,variable,h,target)
            gradient, = torch.autograd.grad(loss.sum(),variable)
        if not torch.isfinite(gradient).all():
            raise ArithmeticError("Invalid optical gradient")
        boundary = torch.stack([x!=x.roll(shift,axis) for shift in (-1,1)
                                for axis in (-1,-2)]).any(0)
        # 两个交替的格点集合各自没有四邻接像素，同一轮不会交换相邻材料。
        valid = boundary & (parity == bool(t%2))
        gain = (gradient*(2*x-1)).masked_fill(~valid,-torch.inf).flatten(1)
        rank = gain.argsort(dim=1,descending=True,stable=True).argsort(dim=1)
        change = (rank[:,None,:]<sizes[None,:,None]) & (gain[:,None,:]>0)
        cells = torch.logical_xor(x[:,None].bool(),change.reshape(8,5,64,64)).to(x.dtype)
        levels = (h[:,None]+dz).clamp(.75,1.25)
        patterns = cells[:,:,None].expand(-1,-1,5,-1,-1).reshape(-1,64,64)
        heights = levels[:,None].expand(-1,5,-1).reshape(-1)
        cost = error(optics,patterns,heights,target).reshape(8,25)
        best,k = cost.min(1)
        x,h = cells[rows,k//5],levels[rows,k%5]
        trace.append(best)
    scores = torch.stack(trace)
    if (torch.diff(scores,dim=0)>1.e-5).any():
        raise ArithmeticError("The unmodified proposal must remain available")
    selected = scores[-1].argsort(stable=True)[:3]
    return dict(image=x[selected],height=h[selected],source=source,
                scores=scores,selected=selected)
