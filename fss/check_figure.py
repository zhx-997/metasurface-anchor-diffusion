import argparse
from pathlib import Path

import numpy as np
import pymupdf

from .geometry import REFERENCE, expand, index_map


def check(path):
    """读取 Howard 论文的压缩版原图，核对参数图和实际金属分布。"""
    with pymupdf.open(path) as doc:
        page = doc[204]
        if page.get_label() != "178" or "Figure 6.1:" not in page.get_text():
            raise ValueError("Expected Figure 6.1 on PDF page 205")
        obj, = page.get_image_info(xrefs=True)
        pix = pymupdf.Pixmap(doc, obj["xref"])
        if (pix.height, pix.width, pix.n, pix.alpha) != (1044, 1200, 3, 0):
            raise ValueError("Unexpected image layout for Figure 6.1")
        pixels = np.asarray(pix.samples_mv).reshape(1044, 1200, 3).astype(np.int32)

    # 左图标号占据格子中心。用内部像素的主色识别相邻半格之间的边界。
    left = pixels[643:940, 127:425]
    colors = np.array([[180, 164, 105], [255, 255, 255], [18, 49, 87], [235, 171, 31]])
    labels = ((left[:, :, None, :] - colors) ** 2).sum(-1).argmin(-1)
    regions = np.empty((15, 30), dtype=int)
    for i, j in np.ndindex(regions.shape):
        block = labels[round(i*19.8)+2:round((i+1)*19.8)-2,
                       round(j*9.9)+2:round((j+1)*9.9)-1]
        regions[i, j] = np.bincount(block.ravel()).argmax()
    np.testing.assert_array_equal(np.diff(regions) != 0, np.diff(index_map()) != 0)
    np.testing.assert_array_equal(regions, regions[:, ::-1])

    # 右图每半格 24×12 像素，仅取远离描边的 16×6。图例上方为金属。
    right = pixels[613:973, 539:899].reshape(15, 24, 30, 12, 3)
    inside = right[:, 4:-4, :, 3:-3]
    legend = pixels[[926, 880], 958]
    palette = colors[[2, 0]]
    np.testing.assert_array_equal(((palette[:, None] - legend) ** 2).sum(-1).argmin(1), [0, 1])
    matches = (inside[..., None, :] == palette).all(-1)
    if not (matches.sum(-1) == 1).all():
        raise ValueError("Unexpected colors inside the metal mask")
    bits = matches[..., 1]
    expected = expand(REFERENCE)[::2, :]
    np.testing.assert_array_equal(bits, np.broadcast_to(expected[:, None, :, None], bits.shape))
    print(f"Figure 6.1(b): 435 adjacent pairs checked, 450/450 half-cells agree, "
          f"{bits.size} interior pixels, {expected.sum()} metal half-cells")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", type=Path)
    check(parser.parse_args().pdf)
