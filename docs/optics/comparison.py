import argparse
from pathlib import Path

from lxml import etree
import matplotlib as mpl
from matplotlib.backends.backend_svg import FigureCanvasSVG
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import FixedLocator
import numpy as np


ROOT=Path(__file__).resolve().parents[2]
TITLE=FontProperties(family="STZhongsong",size=16)
BODY=FontProperties(family="SimSun",size=13)
NUMBER=FontProperties(family="Times New Roman",size=14)
W,H=843.31,344.


def read():
    with np.load(ROOT/"results/b2.npz",allow_pickle=False) as archive:
        assert archive["best_slot"][2,0]==38
        target=archive["condition"][0,:49].reshape(7,7).astype(float)
        measured=archive["power"][2,0,38].reshape(7,7).astype(float)
        wave=float(archive["condition"][0,49])
    # 独立用极角计算屏面位置，行、列分别向下、向右增加。
    m,n=np.meshgrid(np.arange(-3,4),np.arange(-3,4),indexing="ij")
    radius=np.hypot(m,n)
    propagating=radius*wave/2.86<1
    assert propagating.sum()==37
    assert not np.any(measured[~propagating]) and not np.any(target[~propagating])
    m,n,r=tuple(a[propagating] for a in (m,n,radius))
    distance=45*np.tan(np.arcsin(r*wave/2.86))
    unit=np.divide(distance,r,out=np.zeros_like(distance),where=r>0)
    x,y=n*unit,m*unit
    assert np.max(np.abs([x,y]))<88
    return m,n,x,y,target[propagating],measured[propagating]


def panel(fig,left,bottom,width,height):
    ax=fig.add_axes((left/W,bottom/H,width/W,height/H))
    ax.tick_params(direction="out",length=3.2,pad=3,width=.8,labelsize=13)
    return ax


def area(power):
    # Matplotlib 的圆形标记以直径的平方规定尺寸。
    return power*1230.


def plot(out):
    m,n,x,y,p,q=read()
    diff=(q-p)*100
    top=np.argsort(-np.abs(diff),kind="stable")[:5]
    worst=top[0]
    assert (m[worst],n[worst])==(2,-2)
    np.testing.assert_allclose(np.abs(diff).sum()/p.sum(),47.386,atol=.0005)
    mpl.rcParams.update({"font.family":"Times New Roman","svg.fonttype":"path",
                         "svg.hashsalt":"b2-projection-38","axes.linewidth":.85})
    fig=Figure(figsize=(W/72,H/72),facecolor="white")
    FigureCanvasSVG(fig)
    for left,values,label in ((42,p,"目标透射功率"),(322,q,"38 号结构的仿真功率")):
        ax=panel(fig,left,81,218,218)
        ax.set(xlim=(-88,88),ylim=(88,-88),aspect="equal")
        ax.xaxis.set_major_locator(FixedLocator([-80,-40,0,40,80]))
        ax.yaxis.set_major_locator(FixedLocator([-80,-40,0,40,80]))
        for axis in (ax.axhline,ax.axvline):
            axis(0,color="black",linestyle=(0,(3,5)),lw=.45,zorder=-1)
        ax.scatter(x,y,s=area(values),c="black",linewidths=0)
        ax.scatter(x[worst],y[worst],s=22**2,marker="s",edgecolors="black",facecolors="none",linewidths=1.)
        ax.set_title(label,fontproperties=TITLE,pad=13)
        ax.set_xlabel("x  (mm)",fontproperties=NUMBER,labelpad=1)
        ax.text(-.065,1.005,"y (mm)",ha="center",va="bottom",
                fontproperties=NUMBER,transform=ax.transAxes)
    right=panel(fig,623,81,204,218)
    right.set_title("偏差最大的五个级次",fontproperties=TITLE,pad=13)
    right.set(xlim=(-10,5),ylim=(4.5,-.5))
    right.set_xticks([-10,-5,0,5])
    right.set_yticks(range(5),[f"({m[k]}, {n[k]})".replace("-","−") for k in top])
    right.tick_params(axis="y",length=0,pad=6,labelsize=14)
    right.spines[["left","right","top"]].set_visible(False)
    right.axvline(0,color="black",lw=.9)
    right.set_xlabel("仿真减目标（百分点）",fontproperties=BODY,labelpad=2)
    for row,k in enumerate(top):
        d=diff[k]
        right.barh(row,d,height=.37,align="center",color="black")
        right.text(.45 if d<0 else -.45,row,f"{d:+.2f}".replace("-","−"),
                   ha="left" if d<0 else "right",va="center",fontproperties=NUMBER)
    key=panel(fig,0,0,W,39)
    key.set(xlim=(0,W),ylim=(0,39))
    key.axis("off")
    key.plot([19,W-19],[37,37],color="black",lw=.65)
    key.text(24,18,"圆面积表示透射功率",fontproperties=BODY,va="center")
    for px,val in ((175,.01),(249,.05),(327,.2)):
        key.scatter(px,18,s=area(val),c="black",linewidths=0)
        key.text(px+16,18,f"{val:.0%}",fontproperties=NUMBER,va="center")
    key.scatter(445,18,s=15**2,marker="s",edgecolors="black",facecolors="none",linewidths=.95)
    key.text(462,18,"方框标出最大偏差",fontproperties=BODY,va="center")
    key.text(826,18,"屏距 45 mm",fontproperties=BODY,va="center",ha="right")
    out.mkdir(exist_ok=True,parents=True)
    dest=out/"comparison.svg"
    fig.savefig(dest,format="svg",metadata={"Date":None,"Creator":None})
    doc=etree.parse(str(dest))
    for metadata in doc.xpath('//*[local-name()="metadata"]'):
        metadata.getparent().remove(metadata)
    assert not doc.xpath('//*[local-name()="image" or local-name()="script"]')
    doc.write(str(dest),encoding="utf-8",xml_declaration=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=ROOT/".work"/"optics"/"web")
    plot(parser.parse_args().out.resolve())
