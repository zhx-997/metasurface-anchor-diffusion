import numpy as np
import torch
from sklearn.cluster import KMeans


def build_bank(images, k=64):
    """仅用训练图案建库。先消除逐像素重复，周期配准在配对时完成。"""
    images = np.asarray(images, dtype=np.float32)
    if images.ndim != 3 or images.shape[1:] != (64, 64) or not np.isin(images, (0, 1)).all():
        raise ValueError("Expected binary cells of shape (N,64,64)")
    flat = images.reshape(len(images), -1)
    packed = np.packbits(flat.astype(np.uint8), axis=1)
    ids = np.unique(packed, axis=0, return_index=True)[1]
    km = KMeans(k, random_state=42, n_init=3).fit(flat[np.sort(ids)])
    return km.cluster_centers_.reshape(k, 64, 64).clip(0, 1)


@torch.no_grad()
def pair(image, centers):
    """返回锚点编号、使样本对齐到中心的周期平移量和对齐图案。"""
    if image.shape != (64, 64) or centers.ndim != 3 or centers.shape[1:] != (64, 64):
        raise ValueError("Incorrect B2 cell shape")
    x, a = image.double(), centers.double()
    corr = torch.fft.irfft2(torch.fft.rfft2(x).conj() * torch.fft.rfft2(a))
    d = x.square().sum() + a.square().sum((-2, -1), keepdim=True) - 2 * corr
    if not torch.isfinite(d).all():
        raise FloatingPointError("Nonfinite correlation")
    # 近似平局按中心编号、行位移、列位移的顺序选择。
    index = int((d.flatten() <= d.min() + 1e-10).byte().argmax())
    slot, offset = divmod(index, 4096)
    shift = divmod(offset, 64)
    return slot, shift, image.roll(shift, (0, 1))


def starts(centers):
    """高度通道用 1.00 μm / 1.25 μm 初始化。"""
    if not centers.is_floating_point() or centers.shape != (64, 64, 64):
        raise ValueError("Expected the 64 continuous B2 anchors")
    return torch.stack((centers, torch.full_like(centers, 0.8)), dim=1)
