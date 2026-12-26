import argparse
import os
from pathlib import Path
import subprocess

from lxml import etree
import numpy as np
import pymupdf
import shapely


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NAMES = ("B2-system", "01-centers", "02-alignment", "03-noise", "04-denoising",
         "05-loss", "06-candidates", "07-power", "08-rewards", "09-selection")


def binary_mask(page, mask):
    # 以像素为单位合并邻接方格，保留孔洞。每个图案都是可缩放的轮廓。
    rows, cols = np.nonzero(mask)
    cells = shapely.box(cols, rows, cols + 1, rows + 1)
    geom = shapely.coverage_union_all(cells).simplify(0)
    if geom.area != len(rows) or not geom.is_valid:
        raise ValueError("Invalid binary geometry")
    scale = page.rect.width / len(mask)
    shape = page.new_shape()
    for polygon in shapely.get_parts(geom):
        for ring in [polygon.exterior, *polygon.interiors]:
            shape.draw_polyline((np.asarray(ring.coords) * scale).tolist())
    shape.finish(color=None, fill=(0,), even_odd=True)
    shape.commit()


def halftone(page, values):
    # 中心的连续值由黑方块相对面积表示。
    pitch = page.rect.width / len(values)
    shape = page.new_shape()
    for (row, col), v in np.ndenumerate(values):
        if v <= 0:
            continue
        r = .5 * pitch * np.sqrt(float(v))
        x, y = (col + .5) * pitch, (row + .5) * pitch
        shape.draw_rect(pymupdf.Rect(x-r, y-r, x+r, y+r))
    shape.finish(color=None, fill=(0,))
    shape.commit()


def powers(page, values, peak):
    pitch = page.rect.width / 7
    for i in range(1,7):
        page.draw_line((0,i*pitch), (7*pitch,i*pitch), width=.38, color=(0,))
        page.draw_line((i*pitch,0), (i*pitch,7*pitch), width=.38, color=(0,))
    for (row, col), p in np.ndenumerate(values.reshape(7,7)):
        if p > 0:
            r = .46 * pitch * np.sqrt(p / peak)
            page.draw_circle(((col+.5)*pitch, (row+.5)*pitch), r, color=None, fill=(0,))


def draw_plates(path):
    with np.load(HERE / "plates.npz", allow_pickle=False) as f:
        data = dict(f)
    with np.load(REPO / "results/b2.npz", allow_pickle=False) as f:
        bits = np.unpackbits(f["bits"][:,0],axis=-1).reshape(4,64,64,64)
        target = f["condition"][0,:49]
        actual = f["power"][2,0,38]
        if int(f["best_slot"][2,0])!=38:
            raise ValueError("Unexpected B2 candidate numbering")
        relative = np.abs(f["predicted_power"][2,0].astype(float)-target).sum(axis=1)
        order = np.argsort(relative, kind="stable")
        np.testing.assert_array_equal(order[:13],[38,43,50,41,46,9,60,17,8,33,24,3,5])
        np.testing.assert_array_equal(np.argsort(order)[[38,60,59]]+1,[1,7,29])
    with pymupdf.open() as book:
        def panel():
            return book.new_page(width=224, height=224)
        for x in data["group_examples"]:                         # 1–9
            halftone(panel(), x)
        for x in data["prototypes"]:                             # 10–17
            halftone(panel(), x.reshape(16,2,16,2).mean((1,3)))
        for x in data["aligned"]:                                # 18–19
            halftone(panel(), x)
        for x in data["noise_maps"]:                             # 20–24
            binary_mask(panel(), x)
        for x in data["rollouts"].reshape(-1,64,64):             # 25–36
            binary_mask(panel(), x)
        for i in (60,59,38):                                     # 37–39
            binary_mask(panel(), bits[2,i])
        for grid in (target, actual):                            # 40–41
            powers(panel(), grid, max(target.max(),actual.max()))
        if len(book)!=41:
            raise ValueError("Incorrect plate count")
        book.save(path, deflate=True, garbage=4)


def export(book, folder):
    if len(book)!=len(NAMES):
        raise ValueError("The TeX document must contain ten figures")
    for name, page in zip(NAMES, book, strict=True):
        if page.get_images() or abs(page.rect.width - 170*72/25.4) > .15:
            raise ValueError(f"Invalid vector page or horizontal overrun in {name}")
        svg = page.get_svg_image(matrix=pymupdf.Matrix(1.75,1.75), text_as_path=True)
        root = etree.fromstring(svg.encode("utf-8"))
        if root.xpath("//*[local-name()='image' or local-name()='script' or local-name()='foreignObject']"):
            raise ValueError("Unexpected embedded content")
        for elem in root.iter():
            for key in ("stroke", "fill"):
                if elem.get(key) not in (None,"none","#000000","#ffffff","#fff","#000","white","black"):
                    raise ValueError((name,key,elem.get(key)))
        dest = folder / f"{name}.svg"
        dest.write_bytes(svg.encode("utf-8"))
        print(name, f"{dest.stat().st_size/1024:.1f} KiB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work",type=Path,default=REPO/".work"/"figures")
    parser.add_argument("--plates-only",action="store_true")
    args = parser.parse_args()
    out = args.work.resolve()
    out.mkdir(parents=True,exist_ok=True)
    draw_plates(out/"plates.pdf")
    if args.plates_only:
        return
    subprocess.run(["xelatex","-no-shell-escape","-halt-on-error","-interaction=nonstopmode",
                    str(HERE/"model.tex")], cwd=out, check=True,
                   env=dict(os.environ,TEMP=str(out),TMP=str(out)))
    log = (out/"model.log").read_bytes()
    if any(error in log for error in (b"Missing character:", b"Overfull", b"LaTeX Font Warning:")):
        raise RuntimeError("Check fonts and bounding boxes in model.log")
    with pymupdf.open(out/"model.pdf") as book:
        export(book,out)


if __name__=="__main__":
    main()
