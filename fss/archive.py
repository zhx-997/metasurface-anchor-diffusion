import argparse
import json
from pathlib import Path

import numpy as np

from .geometry import REFERENCE
from .response import spectrum


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/howard"
DT = 95.876e-15


def search_grid(results):
    """核对两份第 6.1 节搜索与共用空气参考的网格，返回原搜索参数。"""
    protocol = json.loads((results/"protocol.json").read_text(encoding="utf-8"))
    grid = protocol["grid"]
    expected = dict(n=120, gap=90, pml=16, steps=8000, sample_mm=0., sample_er=1.,
                    sample_loss=0., substrate_mm=grid["substrate_mm"], substrate_er=2.2,
                    substrate_loss=.0009, loss_ghz=15.)
    if (grid != expected or np.ceil(grid["substrate_mm"]*120/6.096) != 5
            or protocol["steps"] != grid["steps"] or protocol["pol"] != "y"):
        raise ValueError("Grid or polarization does not match the saved reference planes")
    return grid


def trace(file, key="trace"):
    with np.load(file, allow_pickle=False) as record:
        if "code" in record:
            np.testing.assert_array_equal(record["code"], REFERENCE)
        values = record[key]
        if values.shape != (60000, 4) or not np.isfinite(values).all():
            raise ValueError(f"Invalid plane history in {file}")
    return values


def collect(work, substrate_mm=.254):
    base = work / "published"
    arrays = dict(code=REFERENCE, dt=DT, substrate_mm=substrate_mm)
    for name in ("empty", "eps2", "eps4", "eps25"):
        folder = base / name
        with np.load(folder/"air.npz", allow_pickle=False) as a:
            for key, value in dict(n=120, gap=90, pml=16, steps=60000, substrate_mm=substrate_mm,
                                   substrate_er=2.2, substrate_loss=.0009, loss_ghz=15.).items():
                if a[key].item() != value:
                    raise ValueError(f"Invalid {key} for {name}")
            er, tangent = {"empty": (1, 0), "eps2": (2, 0), "eps4": (4, 0), "eps25": (2.5, .1)}[name]
            np.testing.assert_allclose([a["sample_er"], a["sample_loss"], a["sample_mm"]],
                                       [er, tangent, 0 if name == "empty" else 3.048])
        air = trace(folder/"air.npz")
        if name == "empty":
            arrays["air"] = air
            arrays["slab"] = trace(folder/"slab.npz")
            arrays["horizontal"] = trace(folder/"x.npz")
        else:
            if name == "eps2":
                arrays["air_load"] = air
            np.testing.assert_array_equal(air, arrays["air_load"])
            direct = work / "direct" / name
            with np.load(direct/"slab.npz",allow_pickle=False) as slab:
                for k, expected in (("substrate_mm",substrate_mm),("sample_er",er),
                                    ("sample_loss",tangent),("sample_mm",3.048)):
                    np.testing.assert_equal(slab[k].item(),expected)
            arrays["direct_"+name] = trace(direct/"y.npz")
            arrays["slab_"+name] = trace(direct/"slab.npz")
        arrays[name] = trace(folder/"y.npz")
        with np.load(folder/"y.npz", allow_pickle=False) as stored:
            s = spectrum(arrays[name], air, DT)
            for key, values in s.items():
                np.testing.assert_allclose(values, stored[key], atol=1e-11, rtol=1e-11)
    if substrate_mm == .254:
        np.testing.assert_array_equal(arrays["air"], trace(work/"large120/air.npz"))
        arrays["rounded_thickness"] = trace(work/"large120/y.npz")
    with np.load(base/"eps25/field_y.npz", allow_pickle=False) as record:
        np.testing.assert_array_equal(record["ghz"], [10.8, 19.16])
        arrays["finite_field"] = record["tangential"]
    for label in ("loss_tangent", "conductivity"):
        maps, differences = [], []
        for i, freq in enumerate((10.8, 19.16)):
            file = work/f"field_check/{label}/{freq:g}.npz"
            with np.load(file, allow_pickle=False) as d:
                np.testing.assert_equal(d["substrate_mm"].item(),substrate_mm)
                if d["frequency"].item() != freq or d["deviation"].item() > 1e-3:
                    raise ValueError("Field check failed")
                maps.append(d["field"])
                differences.append(d["deviation"].item())
                arrays[f"{label}_loss{i}"] = d["sample_loss"]
            arrays[f"{label}{i}"] = trace(file)
        arrays[label+"_field"] = np.stack(maps)
        arrays[label+"_deviation"] = np.asarray(differences)
    np.testing.assert_array_equal(arrays["conductivity0"], arrays["conductivity1"])
    return arrays


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, default=ROOT/".work")
    p.add_argument("--output", type=Path, default=RESULTS/"reference.npz")
    args = p.parse_args()
    data = collect(args.work)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, **data)
    print(len(data), "arrays,", args.output.stat().st_size, "bytes")
