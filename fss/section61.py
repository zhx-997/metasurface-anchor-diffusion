import argparse
import csv
import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from scipy.constants import epsilon_0

from . import archive, audit, confirm, geometry, loading, search_check
from .archive import RESULTS, search_grid
from .objective import PASSBANDS, WINDOWS
from .response import intensity


PUBLISHED = RESULTS / "section61"
SUBSTRATE = .250
SEED = 2025


def records(file):
    with file.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def store_rows(file, rows):
    with file.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def ready(directory, job):
    """每次只发布一个完整的阶段。未完成的工作留在原工作目录下。"""
    if directory.is_dir():
        return
    directory.parent.mkdir(exist_ok=True, parents=True)
    stage = Path(mkdtemp(dir=directory.parent, prefix="stage-")) / "data"
    job(stage)
    stage.rename(directory)
    stage.parent.rmdir()


def protocol(folder):
    config = json.loads((folder/"protocol.json").read_text(encoding="utf-8"))
    grid = search_grid(folder)
    if (grid["substrate_mm"] != SUBSTRATE or config["seed"] != SEED or
            (config["population"],config["generations"]) != (40,25) or
            config["selection"] != "NSGA-II" or config["crossover"] != "two-point" or
            config["mutation"] != 1/120 or config["pass_step_GHz"] != .1 or
            config["fitness"] != "Howard (6.1), minimize both printed terms"):
        raise ValueError("Unexpected section 6.1 protocol")
    np.testing.assert_array_equal(config["windows"], WINDOWS)
    np.testing.assert_array_equal(config["passbands"], PASSBANDS)
    return grid


def flags(rows):
    dual, passed = [], []
    for row in rows:
        valleys = [float(row[f"valley{i}_dB"]) for i in (0, 1)]
        outside = float(row["outside_min_dB"])
        if not np.isfinite([*valleys, outside]).all():
            raise ValueError("Nonfinite transmission in search record")
        both = max(valleys) <= -10 and all(int(row[f"local{i}"]) == 1 for i in (0, 1))
        if both:
            dual.append(int(row["number"]))
        if int(row["sample_pass"]) != int(both and outside >= -4):
            raise ValueError(f"Inconsistent acceptance flag for {row['number']}")
        if both and outside >= -4:
            passed.append(int(row["number"]))
    return dual, passed


def accepted(summary):
    # 除正文中的幅度条件，再检查加密带外频点、两种记录长度和工作频带内的功率和。
    by_length = []
    for n in (40000,60000):
        by_length.append({int(r["number"]) for r in summary if int(r["steps"])==n
                          and int(r["sample_pass"]) and float(r["dense_outside_dB"]) >= -4.
                          and float(r["power_4_to_30"]) <= 1.001})
    return sorted(set.intersection(*by_length))


def compare_patterns(rows, numbers):
    """按本次搜索编号比较通过长时复核的版图。行号与行内位号从 1 开始。"""
    first = None
    for number in numbers:
        encoded = bytes.fromhex(rows[number-1]["bits"])
        code = np.unpackbits(np.frombuffer(encoded, dtype=np.uint8))
        cell = geometry.expand(code)
        if first is None:
            first = code
        changes = np.argwhere((first != code).reshape(15, 8)) + 1
        print(number, "metal squares", int(cell.sum()),
              "bits different from Figure 6.1", np.count_nonzero(code != geometry.REFERENCE),
              "squares different from first", np.count_nonzero(cell != geometry.expand(first)),
              "changed bits [row, column]", changes.tolist())


def examine_reference(folder):
    with np.load(folder/"reference.npz",allow_pickle=False) as src:
        data = dict(src)
    if float(data["substrate_mm"]) != SUBSTRATE or not all(np.isfinite(x).all() for x in data.values()):
        raise ValueError("Invalid raw reference")
    with np.load(RESULTS/"reference.npz",allow_pickle=False) as prior:
        for k in ("air","air_load"):
            np.testing.assert_array_equal(data[k],prior[k])
        np.testing.assert_array_equal(data["empty"],prior["rounded_thickness"])
    with np.load(RESULTS/"digitized.npz",allow_pickle=False) as fig:
        audit.check_spectra(data,fig)
    for kind in ("loss_tangent","conductivity"):
        if np.max(data[kind+"_deviation"]) > 1e-3:
            raise ArithmeticError("Two independent temporal field transforms disagree")
        for i, freq in enumerate((10.8,19.16)):
            tangent = data[f"{kind}_loss{i}"].item()
            v = (tangent*15/freq if kind=="loss_tangent" else
                 2*np.pi*15e9*epsilon_0*2.5*tangent)
            np.testing.assert_allclose(v,.1,atol=1e-12,rtol=0)
            s = audit.sample_plane(data,f"{kind}{i}",True)
            z = audit.remove_propagation(s,2.5,tangent)
            k, = np.flatnonzero(np.isclose(s["ghz"],freq,atol=1e-10,rtol=0))
            print(kind,freq,"GHz, outgoing dB",round(float(audit.db(z[k])),5))
        field = intensity(data[kind+"_field"])
        if field.shape!=(2,120,120):
            raise ValueError("Unexpected field shape")
        hot = np.argsort(field.reshape(2,-1),axis=1,kind="stable")[:,-144:]
        print(kind,"strongest 1% overlap",len(np.intersect1d(*hot)),"of 144")
    return data


def compare_searches(folder):
    a,b = [search_check.read_log(f) for f in (RESULTS,folder)]
    if len(a)!=1000 or len(b)!=1000:
        raise ValueError("Expected two complete searches")
    # 位串相同才作逐图配对。首代之后即使种子相同，亲本也可能不同。
    np.testing.assert_array_equal([r["bits"] for r in a[:40]], [r["bits"] for r in b[:40]])
    by_code = {row["bits"]:row for row in a}
    common = [(by_code[row["bits"]],row) for row in b if row["bits"] in by_code]
    print("Identical initial patterns: 40. Shared throughout search:",len(common))
    first_change = next((int(y["number"]) for x,y in zip(a,b,strict=True)
                         if x["bits"] != y["bits"]), None)
    print("First different pattern at the same position:",first_change)
    for key in ("f0_GHz","f1_GHz","outside_min_dB"):
        diff = np.array([float(y[key])-float(x[key]) for x,y in common])
        print("Matched",key,"mean absolute change",float(np.abs(diff).mean()))
    for name,rows in (("0.254 mm",a),("0.250 mm",b)):
        dual,passed = flags(rows)
        deep = sum(max(float(r["valley0_dB"]),float(r["valley1_dB"])) <= -10 for r in rows)
        print(name,"both minima below threshold",deep,"dual",len(dual),"passed",passed)


def check_paper(folder, data, original_pdf):
    # 图 6.3 的数字化读数可共用。图 6.4 的相关系数取决于此次重新求解的场。
    saved = folder / "digitized.npz"
    if original_pdf is None and not saved.is_file():
        return
    if original_pdf is not None:
        from .paper import read

        fields = {k: data[k+"_field"] for k in ("finite", "loss_tangent", "conductivity")}
        fig = read(original_pdf, fields)
        if saved.is_file():
            with np.load(saved, allow_pickle=False) as copies:
                if set(copies.files) != set(fig):
                    raise ValueError("Incomplete figure data")
                for k in fig:
                    np.testing.assert_allclose(fig[k], copies[k], atol=1e-10, rtol=0)
    else:
        with np.load(saved, allow_pickle=False) as copies:
            fig = dict(copies)
    with np.load(RESULTS/"digitized.npz", allow_pickle=False) as old:
        if set(fig) != set(old.files):
            raise ValueError("Unexpected figure data")
        for k, values in fig.items():
            if k.startswith("rho_"):
                if (values.shape != (2,2,2,2) or not np.isfinite(values).all()
                        or np.any(np.abs(values) > 1.)):
                    raise ValueError("Invalid field correlations")
            else:
                np.testing.assert_array_equal(values,old[k])
    audit.check_fields(data,fig)


def audit_checkpoint(folder, rows, estimates, selected):
    grid = {**protocol(folder), "steps": 60000}
    checked = {}
    with np.load(folder/"shortlist.npz", allow_pickle=False) as short:
        if set(short.files) != {str(n) for n in selected}:
            raise ValueError("Checkpoint and verification set differ")
        for path in sorted((folder/"confirmed").glob("*.npz")):
            n = int(path.stem)
            with np.load(path, allow_pickle=False) as data:
                for key, value in grid.items():
                    np.testing.assert_equal(data[key].item(), value)
                np.testing.assert_equal(np.packbits(data["code"]).tobytes().hex(), rows[n-1]["bits"])
                checked[str(n)] = data["trace"]
                np.testing.assert_array_equal(checked[str(n)][:8000], short[str(n)])
    numbers = sorted(map(int, checked))
    with np.load(folder/"reference.npz", allow_pickle=False) as ref:
        summary = confirm.report(rows, estimates, numbers, checked, ref["air"])
    chosen = accepted(summary)
    print("Checkpoint only. Confirmed so far", chosen)
    print("Still missing 60,000-step results", sorted(selected - set(numbers)))
    print("Loading of an independently searched pattern is pending")
    compare_patterns(rows, chosen)


def audit_run(folder, original_pdf=None, *, checkpoint=False):
    geometry.check()
    g = protocol(folder)
    rows = search_check.read_log(folder)
    with np.load(folder/"ga-check.npz",allow_pickle=False) as data:
        np.testing.assert_array_equal(data["mhz"],np.concatenate(search_check.grids()))
        candidates = search_check.check(rows,data["db"])
    compare_searches(folder)
    estimates = records(folder/"ga-prony.csv")
    if [r["number"] for r in rows] != [r["number"] for r in estimates]:
        raise ValueError("Prony records and search history differ")
    dual,passed = flags(estimates)
    print("Prony dual",len(dual),"also in short",len(set(dual)&set(flags(rows)[0])),"passed",passed)
    if checkpoint:
        audit_checkpoint(folder, rows, estimates, set(candidates.values()) | set(passed))
        check_paper(folder, examine_reference(folder), original_pdf)
        return
    summary = confirm.run(folder)
    if (folder/"shortlist.npz").is_file():
        with np.load(folder/"shortlist.npz",allow_pickle=False) as short, np.load(
                folder/"finalists.npz",allow_pickle=False) as full:
            if set(short.files) != set(full.files):
                raise ValueError("Finalists differ from the checkpoint")
            for key in short.files:
                np.testing.assert_array_equal(full[key][:8000],short[key])
    chosen = accepted(summary)
    print("Confirmed", chosen)
    compare_patterns(rows,chosen)
    if chosen:
        with np.load(folder/"loaded.npz",allow_pickle=False) as rec, np.load(
                folder/"finalists.npz",allow_pickle=False) as traces:
            number = int(rec["number"])
            if number != chosen[0] or rec["substrate_mm"].item()!=g["substrate_mm"]:
                raise ValueError("Loading record does not match the first confirmed design")
            code = rec["code"]
            np.testing.assert_array_equal(np.packbits(code).tobytes().hex(),rows[number-1]["bits"])
            result = loading.report(code,traces[str(number)],rec)
            if not all(np.isfinite(r["peak_power"]) and r["peak_power"] <= 1.001 for r in result):
                raise ArithmeticError("Recheck power in the loading comparison bands")
    elif (folder/"loaded.npz").exists():
        raise ValueError("No candidate eligible for loading")
    data = examine_reference(folder)
    check_paper(folder,data,original_pdf)


def build_reference(work):
    from . import reference, termination, loss
    from .fdtd import Grid

    base = work/"published"
    for name,er,tangent in (("empty",1.,0.),("eps2",2.,0.),("eps4",4.,0.),("eps25",2.5,.1)):
        g = Grid(substrate_mm=SUBSTRATE,sample_mm=0. if name=="empty" else 3.048,
                 sample_er=er,sample_loss=tangent)
        pols = "xy" if name=="empty" else "y"
        air = base/"eps2" if name in ("eps4","eps25") else None
        probes = (10.8,19.16) if name=="eps25" else ()
        ready(base/name,lambda out: reference.run(g,out,pols,air,probes))
        if name!="empty":
            ready(work/"direct"/name,lambda out: termination.run(base/name,out))
    ready(work/"field_check",lambda out: loss.run(base/"eps25",out))
    data = archive.collect(work,substrate_mm=SUBSTRATE)
    with np.load(RESULTS/"reference.npz",allow_pickle=False) as old:
        np.testing.assert_array_equal(data["air"],old["air"])
        np.testing.assert_array_equal(data["air_load"],old["air_load"])
        np.testing.assert_array_equal(data["empty"],old["rounded_thickness"])
    return data


def build(work):
    from . import genetic, short_record

    source, cache, dest = work/"ga1000",work/"forecast",work/"results"
    if dest.exists():
        raise FileExistsError("Use --results to audit a complete build")
    genetic.search(source,SEED,8000,SUBSTRATE)
    g = protocol(source)
    genetic.replay(source)
    ready(work/"evaluated",lambda out: search_check.export(source,out,include_timing=False))
    evaluated = work/"evaluated"
    protocol(evaluated)
    rows = search_check.read_log(evaluated)
    with np.load(evaluated/"ga-check.npz",allow_pickle=False) as d:
        np.testing.assert_array_equal(d["mhz"],np.concatenate(search_check.grids()))
        search_check.check(search_check.read_log(source),d["db"])
    predictions = list(short_record.replay(source,cache))
    prony = evaluated/"ga-prony.csv"
    if not prony.exists():
        store_rows(prony,predictions)
    for current, saved in zip(predictions,records(prony),strict=True):
        for k,v in current.items():
            np.testing.assert_allclose(v,float(saved[k]),atol=1e-6,rtol=0)
    if not (evaluated/"finalists.npz").exists():
        confirm.run(evaluated,work/"confirmed")
    with np.load(evaluated/"finalists.npz",allow_pickle=False) as long_records:
        for key in long_records.files:
            with np.load(source/f"{int(key):04d}.npz",allow_pickle=False) as original:
                np.testing.assert_array_equal(long_records[key][:8000],original["trace"])
                np.testing.assert_equal(np.packbits(original["code"]).tobytes().hex(),rows[int(key)-1]["bits"])
    summary = confirm.run(evaluated)
    chosen = accepted(summary)
    if chosen and not (evaluated/"loaded.npz").exists():
        number = chosen[0]
        bits = np.unpackbits(np.frombuffer(bytes.fromhex(rows[number-1]["bits"]),dtype=np.uint8))
        with np.load(work/"confirmed"/f"{number:04d}.npz",allow_pickle=False) as d:
            np.testing.assert_equal(d["substrate_mm"].item(),g["substrate_mm"])
            np.testing.assert_array_equal(d["code"],bits)
            baseline = d["trace"]
        with np.load(evaluated/"finalists.npz",allow_pickle=False) as saved:
            np.testing.assert_array_equal(baseline,saved[str(number)])
        loaded = loading.solve(bits,g)
        loading.report(bits,baseline,loaded)
        genetic.save(evaluated/"loaded.npz",number=number,code=bits,substrate_mm=SUBSTRATE,**loaded)
    if not (evaluated/"reference.npz").exists():
        genetic.save(evaluated/"reference.npz",**build_reference(work))
    paper = work/"paper"/"digitized.npz"
    if paper.is_file() and not (evaluated/"digitized.npz").exists():
        with np.load(paper, allow_pickle=False) as fig:
            genetic.save(evaluated/"digitized.npz", **dict(fig))
    audit_run(evaluated)
    evaluated.rename(dest)
    print("Complete", dest)
    return dest


if __name__=="__main__":
    p = argparse.ArgumentParser(description="Howard 6.1: 0.250 mm RT/duroid 5880")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--build",type=Path,help="GPU work directory, with raw time traces")
    group.add_argument("--reference",type=Path,help="Recompute only the original cell on GPU")
    group.add_argument("--results",type=Path,help="CPU audit of a completed run, including loading")
    p.add_argument("--pdf",type=Path,help="Optional original compressed dissertation for figure checks")
    args = p.parse_args()
    if args.build or args.reference:
        work = args.build or args.reference
        if work.resolve().is_relative_to(RESULTS.resolve()) or args.pdf is not None:
            raise ValueError("Build outside published results; run the PDF check separately")
        if args.reference:
            from .genetic import save
            paper = work/"paper"
            paper.mkdir(parents=True, exist_ok=True)
            if not (paper/"reference.npz").exists():
                save(paper/"reference.npz",**build_reference(work))
            check_paper(paper,examine_reference(paper),None)
        else:
            build(work)
    elif args.results:
        audit_run(args.results,args.pdf)
    else:
        audit_run(PUBLISHED,args.pdf,checkpoint=True)
