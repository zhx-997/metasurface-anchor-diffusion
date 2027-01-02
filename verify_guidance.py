import argparse
import csv
from pathlib import Path

import numpy as np

from verify_guard import (ROOT, describe, direct_results, retrieve, three_indices,
                          validate_updates)
from verify_mixing import load, relative


LABELS = ("first", "second", "pooled", "feedback", "guided", "guided_first", "guided_anchor")


def interval(delta):
    # 每个波长有两对共用初始噪声的题，重抽样以一对为单位。
    paired = delta.reshape(5,2,2).mean(2)
    draw = np.random.default_rng(20270102).integers(2,size=(20000,5,2))
    batch = paired[np.arange(5)[:,None],draw].mean((1,2))
    return (100*np.quantile(batch,[.025,.975])).round(4)


def guided(folder, goals, test):
    d = load(folder/("holdout_guide.npz" if test else "guide.npz"))
    n = len(goals["condition"])
    if (d["proxy"].shape!=(n,3,13,8) or d["source"].shape!=(n,3,8)
            or d["choice"].shape!=(n,3,3) or d["bits"].shape!=(n,3,13,512)):
        raise ValueError("Incomplete guidance traces")
    if np.any(np.diff(d["proxy"],axis=2)>1.e-5):
        raise ArithmeticError("A proxy update discarded a better design")
    np.testing.assert_array_equal(np.argsort(d["proxy"][:,:,-1],axis=2,kind="stable")[:,:,:3],d["choice"])
    initial, final = np.empty((n,3)), np.empty((n,3))
    winners = []
    for j,c in enumerate(goals["condition"]):
        selected = []
        for k,count in enumerate((128,64,64)):
            r = {key:v[j,k] for key,v in d.items()}
            src = r["source"]
            if np.any((src<0)|(src>=count)) or len(np.unique(src%64))!=8:
                raise ValueError("Unexpected source indices")
            prefix = [r[key][:3] for key in ("bits","height","power")]
            final[j,k],win,initial[j,k] = validate_updates(r,prefix,c)
            selected.append(win)
        winners.append(selected)
    if (final>initial).any():
        raise ArithmeticError("Lost an initial design")
    print("Guided initial 3 mean %",(100*initial.mean(0)).round(4),
          "final mean %",(100*final.mean(0)).round(4),"passes",(final<=.1).sum(0))
    return final,winners


def fixed_order(folder, goals, winners):
    saved = load(folder/"holdout_order15.npz")
    if saved["power"].shape!=(20,8,49) or saved["energy"].shape!=(20,8,2):
        raise ValueError("Incomplete high-order record")
    for j,row in enumerate(winners):
        bits,h = map(np.stack,zip(*row,strict=True))
        np.testing.assert_array_equal(saved["bits"][j],bits)
        np.testing.assert_array_equal(saved["height"][j],h.astype("f4"))
        n = len(np.unique(np.column_stack((bits,h.astype("f4"))),axis=0))
        np.testing.assert_equal(int(saved["solves"][j]),n)
    deviation = abs(saved["energy"]-1).max()
    if deviation>.05:
        raise ArithmeticError("Invalid energy balance")
    print("Order 15 unique solves",int(saved["solves"].sum()),"peak energy deviation",float(deviation))
    responses = saved["power"][:,1:]
    return relative(responses,goals["condition"][:,None,:]), relative(responses,saved["power"][:,:1])


def check_incident(folder, local, check, condition):
    # 第 11 号题的普通反馈分支。比较异常出现当时的可用结果，单独核对两条诊断轨迹。
    alt = load(folder/"countercheck.npz")
    j,k = 11,int(check["slot"])
    np.testing.assert_equal(k,10)
    prefix = relative(local["power"][j,:k],condition)
    recorded = relative(local["power"][j],condition)
    recorded[~local["valid"][j]] = np.inf
    before = prefix.min()
    corrected = float(relative(check["power64"],condition))
    if corrected >= before or np.max(np.abs(alt["energy"]-1))>.05:
        raise ValueError("Invalid counterfactual or energy")
    if alt["power"].shape!=(2,3,49) or alt["parent"].shape!=(2,2):
        raise ValueError("Incomplete continuation")
    for i in range(2):
        np.testing.assert_array_equal(alt["bits"][i,0],check["bits"])
        np.testing.assert_equal(alt["height"][i,0],check["height"].item())
        np.testing.assert_array_equal(alt["power"][i,0],check["power64"])
        errors = np.r_[prefix, relative(alt["power"][i],condition)]
        np.testing.assert_equal(alt["winner"][i],int(errors.argmin()))
        for t in range(2):
            parent = int(errors[:k+t+1].argmin())
            np.testing.assert_equal(alt["parent"][i,t],parent)
            sel = int(alt["proposal"][i,t])
            if not 0<=sel<63 or parent<k:
                raise ValueError("Unexpected diagnostic move")
            delta = (0,-1,1,-2,2,-4,4,-8,8)[sel%9]/256.
            np.testing.assert_allclose(alt["height"][i,t+1],alt["height"][i,parent-k]+delta,
                                       rtol=0,atol=1.e-7)
            changed = np.unpackbits(alt["bits"][i,t+1]^alt["bits"][i,parent-k]).sum()
            np.testing.assert_equal(int(changed),(0,1,2,4,8,16,32)[sel//9])
        print("Case 11 diagnostic",i,"prior/alternate/original best/alternate best %",
              (100*np.array([before,corrected,recorded.min(),errors.min()])).round(5))


def holdout(folder):
    goals = load(folder/"holdout.npz")
    c = goals["condition"]
    np.testing.assert_array_equal(goals["seed"],712000+np.arange(20)//2)
    np.testing.assert_allclose(c[:,49],np.repeat([.8,.85,.9,.95,1.],4),atol=1.e-7)
    if (goals["prior_distance"].item()<1.e-7 or len(np.unique(goals["reference_bits"],axis=0))!=20
            or relative(goals["reference_power"],c).max()>.001):
        raise ValueError("Invalid holdout reference")
    archived = load(folder/"holdout_direct.npz")
    d,base,direct_winners = direct_results(archived,goals,False)
    local = load(folder/"holdout_local.npz")
    check = load(folder/"energy.npz")
    j,k = 11,int(check["slot"])
    np.testing.assert_array_equal(np.argwhere(~local["valid"]),[[j,k]])
    np.testing.assert_array_equal(check["condition"],c[j])
    np.testing.assert_array_equal(check["bits"],local["bits"][j,k])
    np.testing.assert_equal(check["height"].item(),local["height"][j,k])
    np.testing.assert_array_equal(check["power32"],local["power"][j,k])
    if abs(check["energy32"]-1).max()<=.05 or abs(check["energy64"]-1).max()>.05:
        raise ArithmeticError("Invalid energy diagnosis")
    print("Excluded feedback candidate",j,k,"energy",check["energy32"],"double",check["energy64"])
    check_incident(folder,local,check,c[j])
    guide,guided_winners = guided(folder,goals,True)
    errors = np.empty((20,len(LABELS)))
    errors[:,:3] = base
    errors[:,4:] = guide
    winners = []
    for j,goal in enumerate(c):
        init = retrieve(d,j,three_indices(d["pred"][j],goal))
        r = {key:v[j] for key,v in local.items()}
        errors[j,3],feedback,_ = validate_updates(r,init,goal)
        ref = (goals["reference_bits"][j],goals["reference_um"][j])
        winners.append([ref,*direct_winners[j],feedback,*guided_winners[j]])
    return goals,errors,winners


def check_isolated(winners):
    for i,name in enumerate(LABELS,1):
        bits = np.stack([r[i][0] for r in winners])
        images = np.unpackbits(bits,axis=1).reshape(-1,64,64)
        isolated = np.logical_and.reduce([images!=np.roll(images,step,axis)
                                          for axis in (1,2) for step in (-1,1)])
        count = isolated.sum((1,2))
        print(name,"designs containing isolated grid cells",int((count>0).sum()),
              "mean count",round(float(count.mean()),3))


def report(label, errors):
    print(label)
    for i,name in enumerate(LABELS):
        describe(name,errors[:,i],errors[:,0])
    for i in (0,1,3,5,6):
        delta = errors[:,4]-errors[:,i]
        print("Guided minus",LABELS[i],"pp",round(100*float(delta.mean()),4),
              "95% paired interval",interval(delta))


def check_timing(folder, errors):
    names = ("second","feedback","guided","guided_first","guided_anchor")
    times = {name:[] for name in names}
    order = [(j,names[(j//4+p)%5],p) for j in range(0,20,4) for p in range(5)]
    with (folder/"timing.csv").open(encoding="utf8",newline="") as file:
        for row,(j,name,pos) in zip(csv.DictReader(file),order,strict=True):
            if (int(row["target"]),row["method"],int(row["position"]))!=(j,name,pos):
                raise ValueError("Timing run has an unexpected target, method or position")
            duration = float(row["seconds"])
            if not np.isfinite(duration) or duration<=0:
                raise ValueError("Invalid elapsed time")
            np.testing.assert_allclose(float(row["error7"]),errors[j,LABELS.index(name)],atol=1.e-10,rtol=0)
            times[name].append(duration)
    for name,values in times.items():
        print("Median seconds",name,round(float(np.median(values)),4))


def compare(folder):
    print("Development extension, 40 targets")
    guided(folder,load(folder/"targets.npz"),False)
    goals,errors,winners = holdout(folder)
    check_isolated(winners)
    check_timing(folder,errors)
    report("Independent, order 7",errors)
    fixed,same = fixed_order(folder,goals,winners)
    report("Independent, order 15, original targets",fixed)
    report("Independent, order 15, same-order references",same)
    return [dict(target=i,wave_nm=int(round(1000*float(goals["condition"][i,-1]))),
                 method=name,error7=float(errors[i,k]),error15=float(fixed[i,k]),
                 error15_same_order=float(same[i,k])) for i in range(20) for k,name in enumerate(LABELS)]


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results",type=Path,default=ROOT)
    p.add_argument("--write",type=Path)
    args = p.parse_args()
    rows = compare(args.results)
    if args.write:
        with args.write.open("x",encoding="utf8",newline="") as file:
            table = csv.DictWriter(file,fieldnames=rows[0].keys(),lineterminator="\n")
            table.writeheader()
            table.writerows(rows)
    else:
        with (args.results/"holdout.csv").open(encoding="utf8",newline="") as file:
            for saved,row in zip(csv.DictReader(file),rows,strict=True):
                if saved["method"]!=row["method"] or set(saved)!=set(row):
                    raise ValueError("Reported method or fields differ from the simulation archive")
                for key,value in row.items():
                    if key!="method":
                        np.testing.assert_allclose(float(saved[key]),value,atol=1.e-10,rtol=0)
