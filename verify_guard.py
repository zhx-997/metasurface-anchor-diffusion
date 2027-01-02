import argparse
from pathlib import Path

import numpy as np

from b2.budget import shortlist
from verify_mixing import DATA, load, relative


ROOT = DATA.parent/"guard"
N = 40
FLIPS = np.array([0,1,2,4,8,16,32])
OFFSETS = np.array([0,-1,1,-2,2,-4,4,-8,8],dtype="f4")/256
ARM = ("original","direct","paired","physical")
STAGES = ("first","second","merged","first_local","joint_local","anchor_local")


def describe(label, errors, baseline):
    delta = errors - baseline
    print(label, "mean %", round(100*float(errors.mean()),4),
          "passed", int((errors<=.10).sum()), "better/equal/worse",
          int((delta < -1.e-10).sum()), int((abs(delta) <= 1.e-10).sum()),
          int((delta > 1.e-10).sum()))


def paired_interval(delta):
    # 五个波长各四对共用初始噪声的题。每次在波长内整对抽样。
    pairs = delta.reshape(5,4,2).mean(2)
    rng = np.random.default_rng(20270102)
    ix = rng.integers(4,size=(20000,5,4))
    sample = pairs[np.arange(5)[:,None],ix].mean((1,2))
    return 100*np.quantile(sample,[.025,.975])


def three_indices(pred, c):
    order = shortlist(pred,c)
    kept = [tuple(shortlist(pred,c,1,1)[0])]
    for step,k in order:
        if all(k != slot for _,slot in kept):
            kept.append((step,k))
            if len(kept)==3:
                return np.array(kept)
    raise ValueError("Missing distinct seeds")


def retrieve(data, j, slots):
    pos = tuple(slots.T)
    keys = {(s,k):p for s in (0,1) for k,p in zip(data["keep"][j,s],data["power"][j,s],strict=True)}
    return (data["bits"][j][pos],data["raw"][j][pos].clip(.75,1.25),
            np.stack([keys[s,k] for s,k in slots]))


def direct_results(data, goals, history):
    n = len(goals["condition"])
    if history:
        # 原实验另存了诊断功率，只提取实际前 13 名的功率。
        lookup = {tuple(k):p for k,p in zip(data["address"],data["power"],strict=True)}
        keep = data["kept"]
        power = np.array([[[lookup[i,s,k] for k in keep[i,s]] for s in (0,1)] for i in range(n)])
        data = dict(data,keep=keep,power=power)
    else:
        np.testing.assert_array_equal(data["seed"],goals["seed"])
    if (data["bits"].shape!=(n,2,64,512) or data["power"].shape!=(n,2,13,49)
            or data["pred"].shape!=(n,2,64,49) or data["raw"].shape!=(n,2,64)):
        raise ValueError("Malformed direct archive")
    goals_c = goals["condition"]
    predicted = relative(data["pred"],goals_c[:,None,None])
    top = np.argsort(predicted,axis=2,kind="stable")[:,:,:13]
    np.testing.assert_array_equal(data["keep"],top)
    err = np.empty((n,3))
    winners = []
    for j,c in enumerate(goals_c):
        sets = [shortlist(data["pred"][j],c,13,k) for k in (13,0,None)]
        if not history:
            np.testing.assert_array_equal(sets[-1],data["merged"][j])
            np.testing.assert_array_equal(three_indices(data["pred"][j],c),data["joint"][j])
        win = []
        for m,ids in enumerate(sets):
            if len(set(map(tuple,ids)))!=13:
                raise ValueError("Repeated index")
            bits,height,power = retrieve(data,j,ids)
            errors = relative(power,c)
            a = errors.argmin()
            err[j,m] = errors[a]
            win.append((bits[a],height[a]))
        winners.append(win)
    return data,err,winners


def validate_updates(record, starts, c):
    bits,h,p = [record[k] for k in ("bits","height","power")]
    if bits.shape!=(13,512) or h.shape!=(13,) or p.shape!=(13,49) or h.min()<.75 or h.max()>1.25:
        raise ValueError("Invalid budget or design")
    for actual,wanted in zip((bits,h,p),starts,strict=True):
        np.testing.assert_array_equal(actual[:3],wanted)
    errors = relative(p,c)
    if "valid" in record:
        valid = record["valid"]
        if valid.dtype.kind!="b" or valid.shape!=(13,) or not valid[:3].all():
            raise ValueError("Missing valid initial designs")
        errors = np.where(valid,errors,np.inf)
    image = np.unpackbits(bits,axis=1).reshape(13,64,64)
    for t in range(10):
        parent = int(record["parent"][t,0])
        if parent != int(errors[:3+t].argmin()):
            raise ArithmeticError("The best measured design was discarded")
        q = int(record["proposal"][t,0])
        if not 0<=q<63:
            raise ValueError("Invalid proposal")
        k,dh = divmod(q,9)
        np.testing.assert_equal(h[3+t],h[parent]+OFFSETS[dh])
        seq = record["sequence"][t]
        if len(np.unique(seq))!=32 or np.any((seq<0)|(seq>=4096)):
            raise ValueError("Invalid boundary sequence")
        before = image[parent]
        boundary = np.logical_or.reduce([before!=np.roll(before,s,a) for a in (0,1) for s in (-1,1)])
        if not boundary.ravel()[seq].all():
            raise ValueError("Off-boundary update")
        changed = np.flatnonzero(before != image[3+t])
        np.testing.assert_array_equal(changed,np.sort(seq[:FLIPS[k]]))
    best = int(errors.argmin())
    return errors[best],(bits[best],h[best]),errors[:3].min()


def audit_local(folder, goals, data, history):
    archive = load(folder/("history.npz" if history else "updates.npz"))
    bank = load(folder/"anchors.npz")
    results,initial = np.empty((N,3)),np.empty((N,3))
    winners = []
    for j,c in enumerate(goals["condition"]):
        wave, = np.flatnonzero(bank["wave"]==c[-1])
        slots = np.argsort(relative(bank["pred"][wave],c),kind="stable")[:3]
        starts = (retrieve(data,j,shortlist(data["pred"][j],c,3,3)),
                  retrieve(data,j,three_indices(data["pred"][j],c)),
                  (bank["bits"][wave,slots],np.ones(3,dtype="f4"),bank["power"][wave,slots]))
        win = []
        for i,seed in enumerate(starts):
            rec = {k:v[j,i] for k,v in archive.items()}
            results[j,i], selected, initial[j,i] = validate_updates(rec,seed,c)
            win.append(selected)
        winners.append(win)
    if np.any(results>initial):
        raise ArithmeticError("Broken best-so-far check")
    return results,winners


def reassigned(folder, history, data, conditions):
    archive = load(folder/"slots.npz")
    group = slice(0,N) if history else slice(N,2*N)
    other = archive["other_power"][group]
    if other.shape!=(N,2,13,49):
        raise ValueError("Expected two 13-slot cross evaluations per target")
    addresses = {}
    if history:
        raw = load(DATA/"varied_000.npz")
        addresses = {tuple(key):p for key,p in zip(raw["address"],raw["power"],strict=True)}
    counts = []
    for i in range(N):
        missing = 0
        for s in (0,1):
            active = dict(zip(data["keep"][i,s],data["power"][i,s],strict=True))
            for j,k in enumerate(data["keep"][i,1-s]):
                if k in active:
                    np.testing.assert_array_equal(other[i,s,j],active[k])
                elif (i,s,k) in addresses:
                    np.testing.assert_array_equal(other[i,s,j],addresses[i,s,k])
                else:
                    missing += 1
        counts.append(missing)
    np.testing.assert_array_equal(counts,archive["solves"][group])
    own = relative(data["power"],conditions[:,None,None]).min(-1)
    cross = relative(other,conditions[:,None,None]).min(-1)
    # 在同一批题上分别固定第一步和第二步的 13 个起始分支。
    for name,values in (("first list",np.column_stack((own[:,0],cross[:,1]))),
                        ("second list",np.column_stack((cross[:,0],own[:,1])))):
        print(name,"mean %",(100*values.mean(0)).round(4),
              "second worse",int((values[:,1]>values[:,0]+1.e-10).sum()))
    delta = own[:,1]-own[:,0]
    fixed = cross[:,1]-own[:,0]
    selection = own[:,1]-cross[:,1]
    np.testing.assert_allclose(delta, fixed+selection, atol=1.e-12)
    print("Additional solves",sum(counts),"fixed and reselection pp",
          round(float(100*fixed.mean()),5),round(float(100*selection.mean()),5),
          "rescued by keeping first list",np.flatnonzero((delta>1.e-10)&(fixed<=1.e-10)).tolist())
    return own,cross


def evaluate_set(folder, history=False):
    goals = load((DATA if history else folder)/"targets.npz")
    d = load(DATA/"varied_000.npz" if history else folder/"original.npz")
    d,base,w1 = direct_results(d,goals,history)
    local,w2 = audit_local(folder,goals,d,history)
    errors = np.column_stack((base,local))
    print("History" if history else "Fresh")
    reassigned(folder,history,d,goals["condition"])
    for i,key in enumerate(STAGES):
        describe(key,errors[:,i],errors[:,0])
    for i in (0,1,3,5):
        delta = errors[:,4]-errors[:,i]
        print("Joint minus",STAGES[i],"pp",round(100*float(delta.mean()),4),
              "paired 95% interval",paired_interval(delta).round(4))
    winners = [x+y for x,y in zip(w1,w2,strict=True)]
    return goals,errors,winners


def check_orders(folder, goals, winners, order):
    data = load(folder/f"order{order}.npz")
    np.testing.assert_array_equal(data["order"],np.full(N,order))
    for j in range(N):
        refs = [(goals["reference_bits"][j],goals["reference_um"][j])]
        cases = refs + [winners[j][i] for i in (0,1,3,4,5)]
        b,h = map(np.stack,zip(*cases,strict=True))
        np.testing.assert_array_equal(data["bits"][j],b)
        np.testing.assert_array_equal(data["height"][j],h.astype("f4"))
        count = len(np.unique(np.column_stack((b,h.astype("f4"))),axis=0))
        np.testing.assert_equal(int(data["solves"][j]),count)
    peak = float(abs(data["energy"]-1).max())
    if peak>.05 or data["power"].shape!=(40,6,49):
        raise ValueError("Invalid high-order calculation")
    print("Order",order,"solves",int(data["solves"].sum()),"peak energy deviation",peak)
    for label, ref in (("fixed target",goals["condition"][:,:49]),("same order",data["power"][:,0])):
        e = relative(data["power"][:,1:],ref[:,None,:])
        print(label,"mean %",(100*e.mean(0)).round(4),"passed",(e<=.1).sum(0))


def trained_results(folder, goals):
    batches = load(folder/"batches.npz")
    if (batches["rows"].shape!=(512,8) or len(np.unique(batches["rows"]))!=250
            or any(len(np.unique(row))!=8 for row in batches["rows"])):
        raise ValueError("Invalid training batches")
    c = goals["condition"]
    partner = np.arange(N)^1
    np.testing.assert_array_equal(c[:,49],c[partner,49])
    np.testing.assert_array_equal(goals["seed"],goals["seed"][partner])
    results = {}
    for mode in ARM:
        d,err,_ = direct_results(load(folder/f"{mode}.npz"),goals,False)
        slots = np.stack([np.random.default_rng(730100+i//2).choice(64,2,replace=False) for i in range(N)])
        np.testing.assert_array_equal(d["slots"],slots)
        if mode!="original":
            if d["stats"].shape!=(512,2,8,5) or d["gradient"].shape!=(512,3):
                raise ValueError("Unexpected training diagnostics")
            g,h,proxy,regression,total = np.moveaxis(d["stats"],-1,0)
            np.testing.assert_allclose(regression[:,0],0.)
            np.testing.assert_allclose(regression[:,1],np.maximum(0.,proxy[:,1]-proxy[:,0]),atol=1.e-6)
            expected = g + h + (.03*(proxy+regression) if mode=="physical" else 0.)
            np.testing.assert_allclose(expected,total,atol=1.e-6)
            if d["gradient"][:,0].min()<=0:
                raise ArithmeticError("No gradient in the power columns")
        if d["fixed_power"].shape!=(N,2,2,49):
            raise ValueError("Missing fixed branches")
        own = relative(d["fixed_power"],c[:,None,None,:]).mean(2)
        crossed = relative(d["fixed_power"][partner],c[:,None,None,:]).mean(2)
        flips = np.unpackbits(d["bits"] ^ d["bits"][partner],axis=3).sum(3).mean((0,2))
        print(mode,"mean %",(100*err.mean(0)).round(4),"passes",(err<=.10).sum(0),
              "step 2 worse",int((err[:,1]>err[:,0]).sum()),"changed pixels",flips.round(3),
              "swapped minus correct pp",(100*(crossed-own).mean(0)).round(4))
        results[mode] = np.column_stack((err,own,crossed))
        print(mode,"stage 2 swap interval",paired_interval(crossed[:,1]-own[:,1]))
    negative = load(folder/"shifted.npz")
    np.testing.assert_array_equal(negative["labels"],np.roll(batches["rows"],1,axis=1))
    if (negative["labels"]==batches["rows"]).any():
        raise ValueError("Self pairing in the negative control")
    np.testing.assert_array_equal(negative["batch_wave"],np.repeat(batches["waves"][:,None],8,axis=1))
    for key in ("condition","seed"):
        np.testing.assert_array_equal(negative[key],goals[key])
    np.testing.assert_array_equal(negative["slots"],slots)
    if negative["fixed_power"].shape!=(N,2,2,49) or negative["stats"].shape!=(512,2,8,5):
        raise ValueError("Incomplete negative control")
    wrong = negative["fixed_power"]
    neg = (relative(wrong[partner],c[:,None,None,:])-relative(wrong,c[:,None,None,:])).mean(2)
    true = results["paired"][:,5:7]-results["paired"][:,3:5]
    print("Shifted training, swap cost pp",(100*neg.mean(0)).round(4),
          "paired minus shifted pp",(100*(true-neg).mean(0)).round(4),
          "second-stage paired interval",paired_interval(true[:,1]-neg[:,1]))
    return results


def verify(folder):
    evaluate_set(folder,True)
    goals,errors,winners = evaluate_set(folder)
    c = goals["condition"]
    np.testing.assert_allclose(c[:,49],np.repeat([.8,.85,.9,.95,1.],8),atol=1.e-7)
    np.testing.assert_array_equal(goals["seed"],711000+np.arange(40)//2)
    if (goals["prior_distance"].item()<1.e-7 or len(np.unique(goals["reference_bits"],axis=0))!=40
            or relative(goals["reference_power"],c).max()>.001):
        raise ValueError("Duplicate or invalid reference")
    by_model = trained_results(folder,goals)
    np.testing.assert_array_equal(errors[:,:3],by_model["original"][:,:3])
    return goals,errors,winners,by_model


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results",type=Path,default=ROOT)
    args = p.parse_args()
    goals,errors,winners,models = verify(args.results)
    for n in (11,15):
        check_orders(args.results,goals,winners,n)
