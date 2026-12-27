import argparse
import io
from pathlib import Path

import numpy as np
from PIL import Image
import pymupdf
from scipy.stats import spearmanr

from .check_figure import check
from .geometry import REFERENCE, expand
from .response import intensity


CURVES = {
    "empty": ((0, 48, 87), 26, 16),
    "eps2": ((234, 170, 0), 23, 14),
    "eps4": ((224, 79, 57), 18, 12),
}


def extract(doc, page_number, shape):
    info, = doc[page_number-1].get_image_info(xrefs=True)
    blob = doc.extract_image(info["xref"])
    with Image.open(io.BytesIO(blob["image"])) as im:
        data = np.asarray(im.convert("RGB"))
    if data.shape != shape:
        raise ValueError("This extraction uses the original grid of the compressed PDF")
    return data


def read_curves(fig):
    """图 6.3。按原始栅格的坐标刻度换算，剔除文字、交叠和近竖直的线段。"""
    axis = (np.arange(fig.shape[1])-116.)/27.87
    data = {}
    for name, (color, high, split) in CURVES.items():
        mask = (fig == color).all(axis=-1)
        for a, b in [(800, 840), (580, 620), (690, 725)]:
            mask[390:550, a:b] = False
        points = []
        for col in np.flatnonzero((axis >= 2) & (axis <= high)):
            pixels = np.flatnonzero(mask[:, col])
            if len(pixels) >= 4 and np.ptp(pixels) <= 16:
                points.append([axis[col], -(np.median(pixels)-53.5)/8.42])
        minima = []
        for lo, hi in ((2, split), (split, high)):
            yy, xx = np.nonzero(mask & (axis > lo) & (axis < hi))
            bottom = yy.max()
            x = np.median(xx[yy > bottom-4])
            minima.append([(x-116.)/27.87, -(bottom-4-53.5)/8.42])
        data[name] = np.asarray(points)
        data[name+"_valleys"] = np.asarray(minima)
    return data


def read_lossy(fig):
    # 图 6.4 中两条蓝色线分别表示反射和透射。在两个透射谷的底部局部读取。
    r, g, b = fig.astype(np.int32).transpose(2, 0, 1)
    navy = (r < 65) & (b-r > 38) & (b < 130)
    bottom_db = []
    for col, half_width in ((458, 30), (807, 30)):
        rows, _ = np.nonzero(navy[370:638, col-half_width:col+half_width])
        bottom_db.append(-(370 + rows.max() - 4 - 61.)/21.35)
    return np.column_stack(([10.8, 19.16], bottom_db))


def field_test(fig, energy):
    """仅比较图中非金属区颜色排序与切向电场强度排序。"""
    metal = expand(REFERENCE).repeat(4, axis=0).repeat(4, axis=1).astype(bool)
    if energy.shape != (2, 120, 120) or not np.isfinite(energy).all():
        raise ValueError("Expected two finite 120 by 120 intensity maps")
    exposed = ~metal
    interior = exposed.copy()
    for dim in (0, 1):
        for offset in (-1, 1):
            interior &= np.roll(exposed, offset, axis=dim)
    rows = []
    for top in (90, 438):
        panel = fig[top:top+267, 1124:1391]
        patch = np.asarray(Image.fromarray(panel).resize((120, 120), Image.Resampling.BILINEAR))
        for region in (exposed, interior):
            for channel in (0, 1):
                row = [spearmanr(patch[:, :, channel][region], grid[region]).statistic
                       for grid in energy]
                rows.append(row)
    return np.asarray(rows).reshape(2, 2, 2, 2)


def read(path, fields):
    check(path)
    with pymupdf.open(path) as book:
        curves = read_curves(extract(book, 207, (787, 1050, 3)))
        panels = extract(book, 208, (787, 1501, 3))
    curves["eps25_valleys"] = read_lossy(panels)
    for name, field in fields.items():
        curves["rho_"+name] = field_test(panels, intensity(field))
    return curves


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--work", type=Path, default=Path(".work"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with np.load(args.work/"published/eps25/field_y.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["ghz"], [10.8, 19.16])
        fields = {"finite": data["tangential"]}
    for name in ("loss_tangent", "conductivity"):
        maps = []
        for f in (10.8, 19.16):
            with np.load(args.work/f"field_check/{name}/{f:g}.npz", allow_pickle=False) as d:
                if float(d["frequency"]) != f:
                    raise ValueError("Frequency and file label differ")
                maps.append(d["field"])
        fields[name] = np.stack(maps)
    curves = read(args.pdf, fields)
    for name, values in curves.items():
        print(name, len(values), values[:2].round(4))
    if args.output:
        with args.output.open("xb") as stream:
            np.savez_compressed(stream, **curves)
