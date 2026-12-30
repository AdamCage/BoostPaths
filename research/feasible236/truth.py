"""Fresh synthetic samples. Evaluate transfer of the search and actual fitted functions."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
import time
import numpy as np
import pandas as pd
from scipy.special import expit

from boostpaths.fast_routes import CompiledAligned
from boostpaths.feasible_paths import FeasiblePathBoost
from boostpaths.conditional_paths import ConditionalPathBoost
from research.collision234 import game
from research.feasible236 import run as experiment


OUT,MODES,source = experiment.OUT,experiment.MODES,experiment.source
SEEDS = tuple(range(236011,236027))
LAWS = ("center","right","left","random","additive","null")
CAP,WIDTH,N,VALID,TEST = 64,128,4096,819,2048
MEASURES = ("risk","excess","bayes","observed","error","off","native_error","native_off",
            "inner_hit","hit","accepted","selected","cpu")


def jobs():
    return [(law,seed,mode) for seed in SEEDS for law in LAWS for mode in MODES]


def sample(law,seed):
    rng = np.random.default_rng(seed)
    cols = rng.permutation(WIDTH)[:5]
    x = rng.normal(size=(N+TEST,WIDTH))
    cuts = np.full(4,{"right":.45,"left":-.45}.get(law,0.))
    if law=="random":
        cuts = np.random.default_rng([236,seed]).uniform(-.65,.65,4)
    if law not in LAWS:
        raise ValueError(law)

    def signs(v):
        return np.where(v[...,cols[:4]]>cuts,1.,-1.)

    def truth(v):
        bits = signs(v)
        if law=="null":
            return np.zeros(len(v))
        if law=="additive":
            return .75*bits.sum(axis=1)
        return 1.5*bits.prod(axis=1)

    def exact(v,ref):
        out = np.zeros_like(v)
        if law!="null":
            a,b = signs(v),signs(ref)
            changed = a!=b
            delta = 1.5*(a.prod(axis=1)-b.prod())
            part = changed*(delta/np.maximum(changed.sum(axis=1),1))[:,None]
            out[:,cols[:4]] = .75*(a-b) if law=="additive" else part
        return out

    y = (rng.random(len(x))<expit(truth(x))).astype(int)
    return (x[:N],y[:N],x[N:],y[N:],np.arange(N-VALID,N)),cols,cuts,truth,exact


def estimator(mode,seed,length):
    if mode=="conditional":
        return ConditionalPathBoost(n_estimators=length,random_state=seed)
    return FeasiblePathBoost(n_estimators=length,random_state=seed,mode=mode)


@lru_cache(maxsize=1)
def warm():
    rng = np.random.default_rng(236)
    x = rng.normal(size=(420,12))
    y = (x[:,0]*x[:,1]>0.).astype(int)
    for mode in ("conditional","multi"):
        m = estimator(mode,236,4).fit(x,y)
        CompiledAligned().capture(m).decision_function(x[:5])


def fit(job):
    law,seed,mode = job
    data,cols,cuts,truth,exact = sample(law,seed)
    x,y,z,target,val = data
    warm()
    start = time.process_time_ns()
    model = estimator(mode,seed,CAP).fit(x,y,validation_indices=val,groups=np.arange(WIDTH))
    m = CompiledAligned().capture(model)
    cpu = (time.process_time_ns()-start)/1.e9
    raw = m.decision_function(z)
    f = truth(z)
    p = expit(f)
    risk = np.mean(np.logaddexp(0.,raw)-p*raw)
    bayes = np.mean(np.logaddexp(0.,f)-p*f)
    observed = np.mean(np.logaddexp(0.,raw)-target*raw)
    result = game.evaluate(m,x,z,cols,truth,exact,True)
    trace = model.collision_
    def hits(t):
        return int(law not in ("additive","null") and t["conditional"]["passed"]
                   and sorted(t["screen"]["fields"])==sorted(cols[:4]))
    full = trace["full"]
    return json.loads(source.encode(dict(law=law,seed=seed,model=mode,
        risk=float(risk),bayes=float(bayes),excess=float(risk-bayes),observed=float(observed),
        cpu=cpu,cols=cols.tolist(),cuts=cuts.tolist(),rounds=model.rounds_.tolist(),weights=model.weights_.tolist(),
        trace=trace,hit=hits(full),inner_hit=hits(trace["inner"]),accepted=int(full["conditional"]["passed"]),
        selected=full["selected"],data=source.digest(*data,f),pred=source.digest(raw),**result)))


def tables(rows):
    for key,r in zip(jobs(),rows,strict=True):
        if (key!=(r["law"],r["seed"],r["model"]) or max(r["rounds"])>CAP
                or r["native_gap"]>1.e-8 or r["excess"]< -1.e-10):
            raise ValueError(key)
    df = pd.DataFrame(rows)
    if (df.groupby(["law","seed"])[["game","data","bayes","zero"]].nunique()!=1).any().any():
        raise ValueError("Unpaired design")
    return df.groupby(["law","model"],as_index=False)[list(MEASURES)].mean()


def verify():
    if experiment.signature()!=json.loads((OUT/"protocol.json").read_bytes()):
        raise ValueError("Changed inputs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--build",action="store_true")
    flags.add_argument("--replay",action="store_true")
    parser.add_argument("--workers",type=int,default=5)
    args = parser.parse_args()
    verify()
    journal = OUT/"synthetic.jsonl"
    summary = OUT/"laws.csv"
    if args.build and (journal.exists() or summary.exists()):
        raise FileExistsError("Use --replay")
    if args.build or args.replay:
        with ProcessPoolExecutor(args.workers) as pool:
            futures = [pool.submit(fit,k) for k in jobs()]
            for i,future in enumerate(as_completed(futures)):
                future.result()
                if (i+1)%32==0:
                    print(i+1,len(futures),flush=True)
            actual = [f.result() for f in futures]
        verify()
        if args.build:
            tables(actual)
            with journal.open("xb") as f:
                f.writelines(map(source.encode,actual))
        else:
            for i,(before,after) in enumerate(zip(journal.read_bytes().splitlines(),actual,strict=True)):
                prior = json.loads(before)
                prior.pop("cpu")
                after.pop("cpu")
                if prior!=after:
                    raise ValueError(("Changed synthetic fit",i))
            print("Replicated",len(actual),"synthetic fits excluding CPU time.")
    frame = tables(list(map(json.loads,journal.read_bytes().splitlines())))
    body = frame.to_csv(index=False,float_format="%.12g",lineterminator="\n").encode()
    if args.build:
        with summary.open("xb") as f:
            f.write(body)
    if body!=summary.read_bytes():
        raise ValueError("Synthetic summary mismatch")
    print("236 synthetic table verified.")


if __name__=="__main__":
    main()
