import argparse
import os
from pathlib import Path
import subprocess

from lxml import etree
import numpy as np
import pymupdf

from render import HERE, REPO, binary_mask, halftone, powers


def box(page,rect):
    page.draw_rect(rect,width=2.8,color=(1,))
    page.draw_rect(rect,width=1.1,color=(0,))


def plot(page,loss):
    x = np.linspace(0, page.rect.width, len(loss))
    y = page.rect.height*(1-loss/.55)
    page.draw_polyline(np.column_stack([x,y]).tolist(),width=.46,color=(0,))
    page.draw_circle((x[30],y[30]),2.2,width=.6,color=(0,),fill=(1,))


def plates(dest):
    with np.load(HERE/"case.npz",allow_pickle=False) as case:
        loss, coverage = case["loss"],case["coverage"]/4
    with np.load(HERE/"plates.npz",allow_pickle=False) as data:
        paths,advantages,error = data["rollouts"],data["advantages"],data["errors"]
    with np.load(HERE.parent/"replay/stages.npz",allow_pickle=False) as data:
        goal,q = data["target"],data["power"]
        np.testing.assert_allclose(data["losses"][3],loss[30])
    with np.load(HERE.parent/"replay/states.npz",allow_pickle=False) as data:
        center,states = data["anchor"],data["steps"]>=.5
    with np.load(REPO/"results/b2.npz",allow_pickle=False) as data:
        pair = np.unpackbits(data["bits"][1:3,0,38],axis=-1).reshape(2,64,64)
        power = data["power"][1:3,0,38].astype(float)
        target = data["condition"][0,:49].astype(float)
        assert data["seed"][0]==4242 and np.all(data["best_slot"][1:3,0]==38)
        np.testing.assert_array_equal(states[-1],pair[1])
        np.testing.assert_allclose(data["height"][1:3,0,38],[1.010152,1.0105255],atol=5.1e-7)
    np.testing.assert_allclose(np.abs(q-goal).sum(1)/goal.sum(),error,atol=3e-7)
    np.testing.assert_allclose(advantages,[1.34724,0.,0.,.52286],atol=6e-6)
    np.testing.assert_allclose(error,[1.1088,1.2054,1.1845,1.1406],atol=5.e-5)
    np.testing.assert_allclose(np.abs(power-target).sum(1)*100/target.sum(),
                               [47.239,47.386],atol=.0005)
    assert len(loss)==250 and abs(loss[30]-.28677)<.000005
    changed = np.argwhere(pair[0]!=pair[1])
    np.testing.assert_array_equal(changed,[[6,33],[6,34],[8,49],[28,18],[48,32],[58,22]])
    regions = ((6,33),(8,49),(28,18),(48,32),(58,22))
    with pymupdf.open() as pdf:
        def panel():
            return pdf.new_page(width=224,height=224)
        for a in coverage:
            halftone(panel(),a)
        halftone(panel(),center.reshape(32,2,32,2).mean((1,3)))
        plot(pdf.new_page(width=186,height=62),loss)
        # 同一行的目标和各候选共用一个功率标尺。
        peak = max(goal.max(),q.max())
        powers(panel(),goal,peak)
        for structure,grid in zip(paths[-1],q,strict=True):
            binary_mask(panel(),structure)
            powers(panel(),grid,peak)
        for a in (center>=.5,*states):
            binary_mask(panel(),a)
        peak = max(target.max(),power[1].max())
        powers(panel(),power[1],peak)
        powers(panel(),target,peak)
        # 两张全图标出相同的 5 个区域，局部放大图直接裁取 9 × 9 个像素。
        for cell in pair:
            pg=panel()
            binary_mask(pg,cell)
            for r,c in regions:
                box(pg,pymupdf.Rect(c-4,r-4,c+5,r+5)*3.5)
        for cell in pair:
            for r,c in regions:
                pg = panel()
                binary_mask(pg,cell[r-4:r+5,c-4:c+5])
                box(pg,pymupdf.Rect(4,4,6 if r==6 else 5,5)*(224/9))
        assert len(pdf)==31
        pdf.save(dest,deflate=True,garbage=4)


def main():
    cmd = argparse.ArgumentParser(description="Rebuild the empirical B2 figure with XeLaTeX")
    cmd.add_argument("--work",type=Path,default=REPO/".work"/"case")
    out = cmd.parse_args().work.resolve()
    out.mkdir(exist_ok=True,parents=True)
    plates(out/"panels.pdf")
    subprocess.run(["xelatex","-no-shell-escape","-halt-on-error","-interaction=nonstopmode",
                    str(HERE/"case.tex")],cwd=out,check=True,
                   env=dict(os.environ,TEMP=str(out),TMP=str(out)))
    log = (out/"case.log").read_bytes()
    assert not any(s in log for s in (b"Missing character:",b"Overfull",b"LaTeX Font Warning:"))
    with pymupdf.open(out/"case.pdf") as art:
        assert len(art)==1 and not art[0].get_images()
        svg = art[0].get_svg_image(matrix=pymupdf.Matrix(1.75,1.75),text_as_path=True)
        root = etree.fromstring(svg.encode())
        assert not root.xpath('//*[local-name()="image" or local-name()="script" or local-name()="foreignObject"]')
        (out/"case.svg").write_bytes(svg.encode())


if __name__=="__main__":
    main()
