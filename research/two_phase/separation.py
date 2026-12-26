"""Mechanism audit on fresh seeds, see separation-design.md."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.tree import DecisionTreeRegressor

import laws
from boostpaths.phase_model import fit_path
from measure import pair_shape, geometry, decompose
from run import cv_stop, write_csv
from summarize import stat

R = 128
MODES = ("shrink","late","reset","outside","folded")
SERIES = "separation"
laws.SEEDS[SERIES] = 59060


def outside(x,y,xt,k,seed,switch,observer):
    """Fit on current residuals only, then add velocity in function space."""
    full = np.vstack((x,xt)).astype(np.float32)
    n = len(x)
    z = np.zeros((66,len(full),k))
    folded = np.zeros_like(z)
    target = np.eye(k)[y] if k>1 else y[:,None]
    if k==1:
        z[0] = folded[0] = y.mean()
    velocity = np.zeros_like(z[0])
    for t in range(1,66):
        score = z[t-1,:n]
        resid = target - (softmax(score,axis=1) if k>1 else score)
        tree = DecisionTreeRegressor(max_depth=2,min_samples_leaf=6,random_state=seed+t)
        tree.fit(full[:n],(.08*k)*resid)
        observer(t,tree)
        d = tree.predict(full).reshape(-1,k)
        if t<=switch:
            z[t] = folded[t] = z[t-1]+d
        else:
            velocity = .2*d+.4*velocity
            z[t] = z[t-1]+velocity
            folded[t] = folded[t-1]+(.2*(1-.4**(66-t))/.6)*d
    np.testing.assert_allclose(z[-1],folded[-1],atol=1.e-12,rtol=0.)
    return z,folded


def trace_partition(trees,path,start,n):
    """Compare equivalence classes of training rows, not raw leaf numbering."""
    repeat,root,retained,after_change = [],[],[],[]
    prev_feat,prev_map = trees[start]
    for t in range(start+1,66):
        feat,part = trees[t]
        same = np.array_equal(part,prev_map)
        repeat.append(int(same))
        root.append(int(feat==prev_feat))
        v = path[t-1,:n]-path[t-2,:n]
        den = np.square(v).sum()
        if den>1e-22:
            sums = np.zeros((n,v.shape[1]))
            np.add.at(sums,part,v)
            proj = (np.square(sums).sum(1)/np.maximum(1,np.bincount(part,minlength=n))).sum()/den
            retained.append(proj)
            if not same:
                after_change.append(proj)
        prev_feat,prev_map = feat,part
    return dict(repeat=np.mean(repeat),root=np.mean(root),retained=np.mean(retained),
                changed_retained=np.mean(after_change) if after_change else np.nan,
                changed_steps=len(after_change))


def run_unit(job):
    k,world,r = job
    test = laws.evaluation(SERIES,k,world)
    x,y,seed = laws.draw(SERIES,k,world,128,r)
    n = len(y)
    cv = cv_stop(x,y,k,seed)
    adaptive = min((17,33,49),key=lambda t:abs(cv-t))
    plain = fit_path(x,y,test.x,k,"plain",seed)
    weight = laws.weight(y,k)
    stop_risk = weight*laws.conditional(plain[cv,n:],test).mean()
    collected = {}
    for scheme,switch in (("fixed",33),("adaptive",adaptive)):
        start = 33 if scheme=="fixed" else 49
        for mode in MODES:
            trees = {}
            def record(t,tree):
                if t>=switch:
                    leaves = tree.apply(x)
                    _,first,inv = np.unique(leaves,return_index=True,return_inverse=True)
                    trees[t] = tree.tree_.feature[0],first[inv]
            if mode=="outside":
                path,folded = outside(x,y,test.x,k,seed,switch,record)
                partition = trace_partition(trees,path,switch,n)
            elif mode=="folded":
                path = folded
                # These are the same fitted trees, partition diagnostic is from training.
            else:
                path = fit_path(x,y,test.x,k,mode,seed,switch=switch,observer=record)
                partition = trace_partition(trees,path,switch,n)
            np.testing.assert_allclose(path[:switch+1],plain[:switch+1],atol=1.e-13,rtol=0.)
            geom = geometry(path,n,start,65)
            raw = laws.conditional(path[-1,n:],test).mean()
            result = dict(k=k,world=world,r=r,mode=mode,scheme=scheme,switch=switch,cv=cv,
                          stop=stop_risk,weight=weight,risk=weight*raw,
                          **{j:geom[j] for j in ("H","W","H4","W4","S","H0","W0")},**partition)
            collected[(scheme,mode)] = result, path[start::(65-start)//16,n:].copy()
    return collected,y


def run_group(job):
    """Reduce two independent trainings immediately, keeping only scores at t=65."""
    k,w,block = job
    rows = []
    for r in range(block*8,(block+1)*8,2):
        a,y = run_unit((k,w,r))
        b,y2 = run_unit((k,w,r+1))
        scale = np.std(np.r_[y,y2],ddof=1) if k==1 else 1.
        for key,(row,z) in a.items():
            row2,z2 = b[key]
            d,end = pair_shape(z,z2,1./scale)
            for record,curve in ((row,z),(row2,z2)):
                record.update(D=d,end=end)
                rows.append((record,curve[-1].copy()))
    return rows


def summary(df):
    keys = ["k","world","scheme"]
    measures = ("risk","B","V","H","W","S","D","end","H4","W4","H0","W0",
                "repeat","root","retained","changed_steps")
    out = []
    for key,sub in df.groupby(keys):
        arms = {m:part.set_index("r").sort_index() for m,part in sub.groupby("mode")}
        for a,b in (("late","shrink"),("reset","shrink"),("outside","shrink"),
                    ("outside","reset"),("folded","shrink"),("folded","outside"),
                    ("outside","stop"),("outside","fixed")):
            if b=="fixed" and key[-1]=="fixed":
                continue
            left = arms[a]
            if b=="fixed":
                right = df[(df.k==key[0])&(df.world==key[1])&(df.scheme=="fixed")&
                           (df["mode"]==a)].set_index("r").sort_index()
            elif b=="stop":
                right = pd.DataFrame(dict(risk=left.stop))
            else:
                right = arms[b]
            fields = ("risk",) if b in ("fixed","stop") else measures
            for name in fields:
                x,y = left[name],right[name]
                row = dict(zip(keys,key),a=a,b=b,measure=name,mean_a=x.mean(),mean_b=y.mean())
                out.append({**row,**stat(x-y,.01 if name=="risk" else 0.)})
                if name in ("H","W"):
                    out.append({**row,"measure":name+"_90",**stat(x-.9*y)})
    stats = pd.DataFrame(out)
    write_csv(stats,"separation_effects.csv")
    write_csv(df.groupby(keys+["mode"],as_index=False).mean(numeric_only=True),"separation_means.csv")
    write_csv(df,"separation_draws.csv.gz")


def main():
    rows = []
    with ProcessPoolExecutor(max_workers=14) as pool:
        for k,w in product(laws.TASKS,laws.WORLDS):
            jobs = [(k,w,b) for b in range(R//8)]
            res = [pair for part in pool.map(run_group,jobs) for pair in part]
            test = laws.evaluation(SERIES,k,w)
            for scheme,mode in product(("fixed","adaptive"),MODES):
                sub = [(row,z) for row,z in res if row["mode"]==mode and row["scheme"]==scheme]
                data = pd.DataFrame([row for row,_ in sub])
                assert len(data)==R
                weights = data.weight.to_numpy()
                data["B"],data["V"] = decompose(np.stack([z for _,z in sub]),test,weights,
                                                  data.risk.to_numpy()/weights)
                rows.append(data)
            print(k,w,"OK",flush=True)
    summary(pd.concat(rows,ignore_index=True))


if __name__=="__main__":
    main()
