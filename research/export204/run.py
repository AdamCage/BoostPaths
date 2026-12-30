"""204. Per-codebook expansion with exact grouped contributions."""
from pathlib import Path
from statistics import median
import json
import pickle
import time
import numpy as np
import pandas as pd

from research.seal201 import locked
from research.vary199 import run as synthetic
from research.million195 import run as scale
from research.wide194 import run as field
from research.cpu202 import run as pilot
from boostpaths.fast_routes import CompiledAligned

source,seal = pilot.source,pilot.seal
OUT = Path("results/204")
TASKS = ("mobility",*pilot.TASKS,*synthetic.CASES)
REPEATS = dict(single=8,batch=1,explain=2)


def signature():
    locked.verify()
    files = ("research/export204/run.py","research/export204/plan.md",
             "src/boostpaths/fast_routes/__init__.py","src/boostpaths/fast_routes/snapshot.py",
             "results/201/protocol.json","results/202/protocol.json","results/199/protocol.json",
             "research/vary199/run.py","research/million151/panel.py","results/195/protocol.json")
    return dict(order=list(TASKS),repeats=REPEATS,files={f:source.hash_file(f) for f in files})


def load(t):
    if t=="mobility":
        if scale.old.panel.details()!=json.loads((scale.OUT/"protocol.json").read_bytes())["data"]:
            raise ValueError("195 dataset")
        data = scale.old.panel.load()
        return (*data,np.arange(data[0].shape[1])),scale.SEED,scale.CAP
    if t in pilot.TASKS:
        return field.load(t)[0],seal.SEEDS[0],192
    return synthetic.sample(t,synthetic.SEEDS[0])[0],synthetic.SEEDS[0],128


def same(x,y):
    if x.shape!=y.shape or x.dtype!=y.dtype or x.dtype!=np.float64 or x.tobytes()!=y.tobytes():
        raise ValueError("Snapshot mismatch")


def measure(a,b,x,z,g):
    def call(m,k):
        if k=="explain":
            return m.explain(z[:32],reference=x[0],groups=g)
        return m.decision_function(z[:1] if k=="single" else z)
    spans = {}
    for k,reps in REPEATS.items():
        spans[k] = [[],[]]
        for j in range(5):
            for i in ((0,1) if j%2==0 else (1,0)):
                m = (a,b)[i]
                start = time.perf_counter_ns()
                for _ in range(reps):
                    call(m,k)
                spans[k][i].append((time.perf_counter_ns()-start)/reps)
    return spans


def fit(t):
    pilot.bench.search.warm()
    data,s,n = load(t)
    x,y,z,target,tr,val,g = data
    start = time.process_time_ns()
    model = seal.candidate(s,n).fit(x,y,validation_indices=val,groups=g)
    fit_cpu = time.process_time_ns()-start
    start = time.perf_counter_ns()
    snap = CompiledAligned().capture(model)
    capture_ns = time.perf_counter_ns()-start
    encoded = pickle.dumps(snap,protocol=5)
    copy = pickle.loads(encoded)
    raw = model.decision_function(z)
    for obj in (snap,copy):
        same(obj.decision_function(z),raw)
        same(obj.decision_function(z[:1]),raw[:1])
    max_error,checks = 0.,[]
    for groups in (g,g%3):
        for ref in x[:4]:
            base,p = model.explain(z[:32],reference=ref,groups=groups)
            for obj in (snap,copy):
                b,q = obj.explain(z[:32],reference=ref,groups=groups)
                same(p,q)
                same(np.asarray(b).reshape(-1),np.asarray(base).reshape(-1))
                max_error = max(max_error,float(np.max(abs(b+q.sum(axis=1)-raw[:32]))))
            checks.append(source.digest(p))
    if max_error>1.e-9 or not np.isfinite(raw).all():
        raise ValueError("Invalid reference sum")
    spans = measure(model,snap,x,z,g)
    return dict(task=t,seed=s,cap=n,n_train=len(x),n_test=len(z),width=len(g),groups=len(set(g)),
                trees=int(sum(model.rounds_)),modified=int(sum(model.aligned_counts_)),
                extra=len(snap.origins_)-len(g),direct_bytes=len(pickle.dumps(model,protocol=5)),
                snapshot_bytes=len(encoded),buffers=snap.nbytes_,raw=source.digest(raw),checks=checks,
                error=max_error,**seal.old.old.old.bench.previous.metrics(raw,target),
                cpu=dict(fit_ns=fit_cpu,capture_ns=capture_ns,spans=spans))


def tables(rows):
    results = []
    for t,r in zip(TASKS,rows,strict=True):
        if r["task"]!=t or r["error"]>1.e-9 or len(r["checks"])!=8:
            raise ValueError(t)
        v = {k:a for k,a in r.items() if k not in ("cpu","checks","raw")}
        v.update(fit_s=r["cpu"]["fit_ns"]/1.e9,capture_ms=r["cpu"]["capture_ns"]/1.e6)
        for k,(a,b) in r["cpu"]["spans"].items():
            v[k+"_ms"],v[k+"_fast_ms"] = median(a)/1.e6,median(b)/1.e6
            v[k+"_speedup"] = median(a)/median(b)
        results.append(v)
    df = pd.DataFrame(results)
    return dict(tasks=df,means=pd.DataFrame([df.median(numeric_only=True).to_dict()]))


def jobs():
    return TASKS


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
