from io import BytesIO

from lxml import etree
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
import numpy as np

from .archive import RESULTS, ROOT
from .audit import CASES, db, notches, remove_propagation
from .geometry import REFERENCE, expand
from .objective import PASSBANDS, WINDOWS
from .response import intensity, spectrum


plt.rcParams.update({
    "font.family": ["Times New Roman", "SimSun", "DejaVu Sans"],
    "font.size": 10.5, "axes.linewidth": .7, "axes.unicode_minus": True,
    "axes.spines.right": False, "axes.spines.top": False, "legend.frameon": False,
    "mathtext.fontset": "stix", "xtick.direction": "out", "ytick.direction": "out",
    "svg.fonttype": "path", "svg.hashsalt": "howard-6", "path.simplify": False,
})


def save(fig, filename):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    area = fig.bbox
    seen = []
    for text in fig.findobj(matplotlib.text.Text):
        if text.get_visible() and text.get_text().strip():
            box = text.get_window_extent(renderer)
            if box.width and not (area.contains(box.x0, box.y0) and area.contains(box.x1, box.y1)):
                raise ValueError(f"Text outside figure: {text.get_text()}")
            for prior, label in seen:
                if box.overlaps(prior):
                    raise ValueError(f"Overlap: {label} and {text.get_text()}")
            seen.append((box, text.get_text()))
    path = ROOT / "docs" / filename
    buffer = BytesIO()
    fig.savefig(buffer, format="svg", metadata={"Date": None, "Creator": "Matplotlib"})
    parser = etree.XMLParser(no_network=True, resolve_entities=False, remove_blank_text=True)
    svg = etree.fromstring(buffer.getvalue(), parser=parser)
    if svg.xpath("//*[local-name()='image' or local-name()='foreignObject' or local-name()='script']"):
        raise ValueError("Expected vector-only plot")
    path.write_bytes(etree.tostring(svg, encoding="UTF-8", xml_declaration=True, pretty_print=True))
    plt.close(fig)
    print(path.name, path.stat().st_size, "bytes")


def transmission(d, paper):
    fig = plt.figure(figsize=(7.55, 7.46))
    axes = [fig.add_axes([.106, .693-.304*i, .855, .213]) for i in range(3)]
    legend = {}
    for i, (ax, name) in enumerate(zip(axes, ("empty", "eps2", "eps4"), strict=True)):
        er, _, high = CASES[name]
        air = d["air" if i == 0 else "air_load"]
        s = spectrum(d[name], air, float(d["dt"]))
        f = s["ghz"]
        sel = f <= high
        t = s["s21"]
        if i:
            legend["finite"], = ax.plot(f[sel], db(t)[sel], color=".48", lw=1.2, ls=(0, (5, 2.5)))
            direct = spectrum(d["direct_"+name], air, float(d["dt"]))
            t = remove_propagation(direct, er, 0)
        legend["calc"], = ax.plot(f[sel], db(t)[sel], lw=1.2, color="black")
        pts = paper[name][::14]
        legend["curve"], = ax.plot(pts[:, 0], pts[:, 1], "o", ms=3.8, mec=".1", mew=.75, mfc="white")
        graph = paper[name+"_valleys"]
        legend["valley"], = ax.plot(*graph.T, "x", ms=6.5, mew=1.2, color=".32")
        label = ("(a)  空载", r"(b)  $\varepsilon_r=2$", r"(c)  $\varepsilon_r=4$")[i]
        ax.set_title(label, loc="left", pad=6, fontsize=11.5)
        p, q = notches(f, t, high)[:, 0]
        ax.set_title(f"两个谷的位置    {p:.2f}  /  {q:.2f} GHz", loc="right", pad=6, fontsize=10.5)
        ax.set(xlim=(2, high), ylim=(-72, 2), ylabel="透射幅度 (dB)")
        ax.set_xticks(np.arange(2, high+.1, 2))
        ax.set_yticks([-60, -40, -20, 0])
        ax.grid(axis="y", color=".84", lw=.5)
        ax.set_axisbelow(True)
    axes[-1].set_xlabel("频率 (GHz)")
    fig.legend(list(legend[k] for k in ("calc", "finite", "curve", "valley")),
               ["空载或介质侧出射", "有限样品后方空气侧", "图 6.3 线段取样", "图示谷底"],
               ncol=4, loc="upper center", bbox_to_anchor=(.51, 1.003),
               fontsize=9.8, handlelength=2, handletextpad=.58, columnspacing=1.35)
    save(fig, "howard-spectra.svg")


def cell_edges(mask):
    lines = []
    for axis in (0, 1):
        change = mask != np.roll(mask, 1, axis=axis)
        for y, x in np.argwhere(change):
            lines.append([(x, y), (x+1-axis, y+axis)])
    return lines


def draw_mask(ax, mask):
    squares = [[(x, y), (x+1, y), (x+1, y+1), (x, y+1)] for y, x in np.argwhere(mask)]
    ax.add_collection(PolyCollection(squares, facecolors="black", edgecolors="black", linewidths=.12))


def draw_fields(d, paper):
    fig = plt.figure(figsize=(7.55, 5.86))
    mask = expand(REFERENCE)
    fields = intensity(d["loss_tangent_field"])
    for i, title in enumerate(("图 6.1(b) 金属版图", "10.80 GHz", "19.16 GHz")):
        ax = fig.add_axes([.065+.317*i, .585, .27, .348])
        ax.set_title(title, fontsize=11.5, pad=7)
        ax.set(xlim=(0, 30), ylim=(30, 0), xticks=[], yticks=[], aspect="equal")
        ax.spines["right"].set_visible(True)
        ax.spines["top"].set_visible(True)
        if not i:
            draw_mask(ax, mask)
        else:
            a = fields[i-1]
            relative = 10*np.log10(np.maximum(a/a.max(), 1e-4))
            coord = (np.arange(120)+.5)/4
            x = np.r_[0., coord, 30.]
            z = np.pad(relative, 1, mode="edge")
            levels = np.arange(-40, 1, 5)
            ax.contourf(x, x, z, levels=levels, cmap="Greys", vmin=-40, vmax=0)
            ax.add_collection(LineCollection(cell_edges(mask), linewidths=.36, colors=".18"))
    fig.text(.2, .55, "黑色区域为金属", ha="center", va="center", fontsize=9.7)
    fig.text(.675, .55, "切向电场相对各自峰值的幅度 (dB)", ha="center", va="center", fontsize=9.7)
    scale = fig.add_axes([.448, .506, .454, .018])
    scale.contourf(np.linspace(-40, 0, 401), [0, 1], np.tile(np.linspace(-40, 0, 401), (2, 1)),
                   levels=np.arange(-40, 1, 5), cmap="Greys", vmin=-40, vmax=0)
    scale.set(yticks=[], xticks=[-40, -30, -20, -10, 0])
    scale.tick_params(axis="x", labelsize=9, length=2)
    scale.spines["top"].set_visible(True)
    scale.spines["right"].set_visible(True)
    ax = fig.add_axes([.105, .11, .854, .247])
    for key, loss, style, color, label in (
        ("direct_eps25", .1, "--", ".42", "15 GHz 处损耗角正切为 0.1"),
        ("conductivity0", float(d["conductivity_loss0"]), "-", "black", "电导率为 0.1 S/m"),
    ):
        s = spectrum(d[key], d["air_load"], float(d["dt"]))
        f = s["ghz"]
        t = remove_propagation(s, 2.5, loss)
        ax.plot(f, db(t), ls=style, lw=1.2, color=color, label=label)
    for i, freq in enumerate((10.8, 19.16)):
        s = spectrum(d[f"loss_tangent{i}"], d["air_load"], float(d["dt"]))
        t = remove_propagation(s, 2.5, float(d[f"loss_tangent_loss{i}"]))
        ax.plot(freq, db(t[np.argmin(abs(f-freq))]), "s", ms=5, mfc="white", mec="black",
                label="该频点损耗角正切为 0.1" if not i else None)
    ax.plot(*paper["eps25_valleys"].T, "x", color="black", ms=7, mew=1.25, label="图 6.4 谷底读数")
    ax.set(xlim=(4, 23), ylim=(-29, 1), xlabel="频率 (GHz)", ylabel="透射幅度 (dB)")
    ax.set_xticks(np.arange(4, 23, 2))
    ax.set_yticks([-25, -20, -15, -10, -5, 0])
    ax.grid(axis="y", color=".85", lw=.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.025), ncol=2, fontsize=9.5,
              handlelength=2.4, borderaxespad=.25, labelspacing=.36)
    save(fig, "howard-fields.svg")


def candidate(d, baseline, loads):
    fig = plt.figure(figsize=(7.55, 5.45))
    cell = fig.add_axes([.06, .574, .248, .344])
    cell.set(xlim=(0, 30), ylim=(30, 0), xticks=[], yticks=[], aspect="equal")
    cell.spines["top"].set_visible(True)
    cell.spines["right"].set_visible(True)
    cell.set_title(f"独立搜索第 {int(loads['number'])} 个版图", pad=8)
    grid = expand(loads["code"])
    draw_mask(cell, grid)
    fig.text(.184, .533, f"金属覆盖率 {grid.mean():.1%}", ha="center", va="center")
    ax = fig.add_axes([.415, .574, .545, .344])
    ax.set(xlim=(4, 30), ylim=(-68, 2), ylabel="透射幅度 (dB)", xticks=np.arange(4, 31, 4),
           yticks=[-60, -40, -20, 0])
    ax.set_title("空载双谷与带外要求", pad=8)
    base = spectrum(baseline, d["air"], float(d["dt"]))
    for left, right in WINDOWS:
        ax.axvspan(left, right, color=".91", lw=0)
        ax.hlines(-10, left, right, colors="black", linestyles="dotted", lw=1.1)
    for left, right in PASSBANDS:
        ax.hlines(-4, left, right, colors="black", linestyles="dashed", lw=1.1)
    ax.plot(base["ghz"], db(base["s21"]), lw=1.25, color="black")
    for freq, level in notches(base["ghz"], base["s21"], 30):
        ax.text(freq, level-5, f"{freq:.2f}", ha="center", va="center")
    ax.set_xlabel("频率 (GHz)")
    ax = fig.add_axes([.107, .115, .853, .262])
    ax.plot(base["ghz"], db(base["s21"]), lw=.98, ls=":", color=".3", label="空载")
    for er, stop, style in [(2, 23, "--"), (4, 18, "-")]:
        s = spectrum(loads[f"eps{er}"], d["air_load"], float(d["dt"]))
        subset = s["ghz"] <= stop
        ax.plot(s["ghz"][subset], db(s["s21"][subset]), ls=style, lw=1.22,
                color="black", label=f"加载介质，相对介电常数 {er}")
    ax.set(xlim=(2, 26), ylim=(-78, 2), xticks=np.arange(2, 27, 2), yticks=[-60, -40, -20, 0],
           ylabel="透射幅度 (dB)", xlabel="频率 (GHz)")
    ax.grid(axis="y", color=".84", lw=.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), borderaxespad=.1, ncol=3, fontsize=9.5)
    save(fig, "howard-search.svg")


if __name__ == "__main__":
    with np.load(RESULTS/"reference.npz", allow_pickle=False) as source:
        d = dict(source)
    with np.load(RESULTS/"digitized.npz", allow_pickle=False) as paper:
        transmission(d, paper)
        draw_fields(d, paper)
    with np.load(RESULTS/"loaded.npz", allow_pickle=False) as loads, np.load(RESULTS/"finalists.npz", allow_pickle=False) as verified:
        candidate(d, verified[str(int(loads["number"]))], loads)
