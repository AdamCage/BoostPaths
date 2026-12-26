"""Independent histories for the selected regression contrast. See repeat-design.md."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import assessment as source
from boostpaths import local_phase as lp, phase_model

HERE = Path(__file__).parent
PLAN = "ee1746fe404ba54b107685c5feccc4ba011d785262dc0bdd6d8938c74645120b"
N, R, SEED = 128, 192, 60377
WORLDS = ("contrast","additive")
GRID = lp.GRID
assert SEED not in source.SERIES.values()
source.SERIES["repeat"] = SEED
MODES = ("hard","cv","post","post_global","plain","local","global","x5","x6",
         "random_hard","random_post")
COMPARISONS = (("hard","cv"),("hard","random_hard"),("hard","plain"),("hard","post"),
               ("hard","global"),("post","post_global"),("post","random_post"),
               ("post","global"),("local","global"),("local","post"),
               ("x5","cv"),("x6","cv"),("x5","hard"),("x6","hard"),("x5","x6"))


def check_sources():
    def digest(file):
        return sha256(Path(file).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    assert digest(HERE/"repeat-design.md")==PLAN
    hashes = json.loads((HERE/"main_inputs.json").read_text())["files"]
    for module in (source,source.laws,lp,phase_model):
        assert digest(module.__file__)==hashes[Path(module.__file__).name]


def group_rule(losses,x,xt,col):
    train = x[:,col]>0
    test = xt[:,col]>0
    base = losses.mean(axis=0)
    times = []
    for value in (False,True):
        group = losses[train==value]
        expected = (group.sum(axis=0)+24*base)/(len(group)+24)
        if len(group):
            np.testing.assert_allclose(expected,np.average([group.mean(0),base],axis=0,
                                                           weights=[len(group),24]),atol=1.e-10)
        times.append(GRID[expected.argmin()])
    return np.where(test,times[1],times[0])


def one(job):
    world,r = job
    x,y,seed = source.draw("repeat",1,world,r,N)
    z = np.random.default_rng([SEED,91,1,r]).normal(size=(512,12))
    te = source.generate(z,1,world)
    model = lp.LocalPhaseBoost(k=1,seed=seed,controls=False).fit(x,y)
    paths = model.paths(te.x)
    full = model.global_transition_
    trees = lp._fit_weighted(x,y,1,seed,np.full(N,full),.15)
    paths["global"] = lp._path(te.x,trees,1,y.mean(),np.full(len(z),full),.15)
    if r==0:
        ref = lp.LocalPhaseBoost(k=1,seed=seed,controls=True).fit(x,y).paths(te.x)
        for k,v in paths.items():
            np.testing.assert_allclose(v,ref[k],atol=1.e-10,rtol=0.)
    assert model.rule_.losses.shape==(N,len(GRID))
    tau = {"hard":model.rule_.times(paths["plain"]),"cv":np.full(len(z),full)}
    for j in (5,6):
        tau[f"x{j}"] = group_rule(model.rule_.losses,x,te.x,j-1)
    final = {k:v[-1] for k,v in paths.items()}
    for key,times in tau.items():
        scores = paths["plain"][times,np.arange(len(z))]
        if key in final:
            np.testing.assert_allclose(final[key],scores,atol=1e-10,rtol=0.)
        else:
            final[key]=scores
    stats = {k:source.conditional(f,te) for k,f in final.items()}
    for method,gain in (("hard",0.),("post",.15)):
        pilot = paths["plain"][GRID]
        costs = (pilot[:,:,0]+gain*(pilot[-1,:,0]-pilot[:,:,0])-te.target[:,0])**2+1.
        chosen,random = source.allocation(costs,tau["hard"])
        np.testing.assert_allclose(chosen,stats[method],atol=1.e-10,rtol=0.)
        probs = (GRID[:,None]==tau["hard"]).mean(axis=1)
        stats["random_"+method] = probs @ costs
        np.testing.assert_allclose(random,stats["random_"+method].mean(),atol=1.e-10,rtol=0.)
    scale = source.weight(y,1)
    pos = te.x[:,4]>0
    row = dict(world=world,r=r,seed=seed,weight=scale,n_pos=pos.sum())
    for method in MODES:
        risk = stats[method]*scale
        row.update({method:risk.mean(),method+"_neg":risk[~pos].mean(),
                    method+"_pos":risk[pos].mean()})
    for key,t in tau.items():
        row.update({f"{key}_tau":t.mean(),f"{key}_tau_neg":t[~pos].mean(),
                    f"{key}_tau_pos":t[pos].mean(),f"{key}_gap":t[pos].mean()-t[~pos].mean()})
    return row


def batch(key):
    world,r = key
    with threadpool_limits(limits=1):
        return [one((world,j)) for j in range(r,r+4)]


def collect(jobs):
    t0 = time.perf_counter()
    keys = [(world,i) for i in range(0,R,4) for world in WORLDS]
    records=[]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i,block in enumerate(pool.map(batch,keys),1):
            records.extend(block)
            if i%12==0:
                print(len(records),"of",2*R,"in",round(time.perf_counter()-t0,1),"s",flush=True)
    check_sources()
    pd.DataFrame(records).to_csv(HERE/"repeat-runs.csv",index=False,lineterminator="\n")


def summarize(raw):
    draws = np.random.default_rng(60378).integers(0,R,(20000,R))
    counts = np.stack([np.bincount(v,minlength=R) for v in draws]).astype(float)/R
    curves,summary = [],[]
    assert len(raw)==2*R
    for world in WORLDS:
        s = raw[raw.world==world].sort_values("r")
        np.testing.assert_array_equal(s.r,np.arange(R))
        np.testing.assert_array_equal(s.seed,SEED*10000+100*s.r+7)
        assert np.isfinite(s.drop(columns=["world"])).all().all()
        for mode in MODES:
            p = s.n_pos/512
            np.testing.assert_allclose(s[mode],p*s[mode+"_pos"]+(1-p)*s[mode+"_neg"],atol=1e-10)
            summary.append(dict(world=world,method=mode,mean=s[mode].mean(),
                                raw=(s[mode]/s.weight).mean(),neg=s[mode+"_neg"].mean(),
                                pos=s[mode+"_pos"].mean(),**{k:s[mode+"_"+k].mean()
                                  for k in ("tau","tau_neg","tau_pos","gap") if mode+"_"+k in s}))
        for label,suffix in (("risk",""),("raw",""),("x5neg","_neg"),("x5pos","_pos")):
            delta = np.stack([(s[a+suffix]-s[b+suffix]).to_numpy() for a,b in COMPARISONS],axis=1)
            if label=="raw":
                delta /= s.weight.to_numpy()[:,None]
            intervals = np.quantile(counts@delta,[.025,.975],axis=0)
            for i,(a,b) in enumerate(COMPARISONS):
                v = delta[:,i]
                curves.append(dict(world=world,metric=label,left=a,right=b,mean=v.mean(),
                                   se=v.std(ddof=1)/np.sqrt(R),low=intervals[0,i],high=intervals[1,i],
                                   wins=int((v< -1e-12).sum()),ties=int((abs(v)<=1e-12).sum()),
                                   n=R))
    return {"effects":pd.DataFrame(curves),"summary":pd.DataFrame(summary)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit",action="store_true")
    parser.add_argument("--jobs",type=int,choices=range(1,9),default=6)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    check_sources()
    if args.refit:
        collect(args.jobs)
    raw = pd.read_csv(HERE/"repeat-runs.csv")
    if args.replay:
        for world in WORLDS:
            for r in (0,95,191):
                saved = raw[(raw.world==world)&(raw.r==r)].reset_index(drop=True)
                pd.testing.assert_frame_equal(pd.DataFrame([one((world,r))]),saved,atol=1e-10,rtol=0.)
        print("Replayed 6 histories including full-controls checks")
    with threadpool_limits(limits=1):
        tables = summarize(raw)
    for name,frame in tables.items():
        path = HERE/f"repeat-{name}.csv"
        if args.refit:
            frame.to_csv(path,index=False,lineterminator="\n")
        else:
            pd.testing.assert_frame_equal(frame,pd.read_csv(path),atol=1e-10,rtol=0.)
    print(tables["effects"].query("metric=='risk'").to_string(index=False,float_format="%.6f"))


if __name__=="__main__":
    main()
