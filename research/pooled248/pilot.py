"""Transparent development panel from study 247. Never counted as new evidence."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
import json
from pathlib import Path
import sys
from time import process_time_ns

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.guarded247 import ledger as old
from research.guarded247.ledger import require

OUT = ROOT/"results/248"
CACHE = ROOT/"outputs/pooled248"
# Historical defaults during the exploratory pass, before final configuration.
BASE = dict(learning_rate=.09,l2=2.,exception=1.,logit_l2=0.)
GRID = dict(
    shared=dict(mode="shared"),
    pooled=dict(mode="pooled"),
    axis=dict(mode="axis"),
    joint=dict(),
    soft=dict(coupling=.5),
    stiff=dict(coupling=16.),
    narrow=dict(max_depth=6,learning_rate=.12),
    slow=dict(learning_rate=.05,l2=6.),
    deep=dict(max_depth=9,coupling=1.),
    cheap=dict(exception=.4),
    strict=dict(exception=2.),
    dense=dict(min_leaf=2),
    loose=dict(min_leaf=2,coupling=.5,exception=2.),
    broad=dict(min_leaf=16),
    weak=dict(coupling=0.),
    ridge=dict(l2=8.,coupling=1.),
)


@lru_cache(maxsize=1)
def init():
    import numpy as np
    from threadpoolctl import threadpool_limits
    from boostpaths.pooled_paths import PooledBoost
    global limits
    limits = threadpool_limits(limits=1)
    x = np.arange(600).reshape(200,3)
    PooledBoost(2).fit(x,np.arange(200)%2,eval_set=(x,np.arange(200)%2))


def fit(task,j,info,grid=GRID):
    import numpy as np
    from research.guarded247 import data,audit
    from boostpaths.pooled_paths import PooledBoost
    train,valid,test = (data.part(task,j,i,info) for i in range(3))
    out = {}
    for mode,cfg in grid.items():
        start = process_time_ns()
        model = PooledBoost(**{**BASE,**cfg}).fit(*train,eval_set=valid)
        raw = model.decision_function(valid[0])
        elapsed = process_time_ns()-start
        curve = model.validation_curve_
        loss = float(np.logaddexp(0.,(1.-2.*valid[1])*raw).mean())
        require(abs(loss-curve.min())<1.e-10,"Stopping")
        score = audit.score(test[1],model.decision_function(test[0]))
        out[mode] = dict(key=[task,j,mode],rounds=model.n_estimators_,attempts=len(curve),
                         valid=loss,curve=old.path_hash(curve.tolist()),cpu=elapsed,
                         structure=audit.structure(model),shared=int(model.shared_.sum()),**score)
    return out


def verify(file,grid=GRID):
    rows = old.read(file)
    meta = old.plan()["meta"]
    require(list(rows)==[(t,j,a) for t in sorted(meta) for j in range(3) for a in grid],"Pilot design")
    for (_,_,m),r in rows.items():
        h = r["structure"]
        require(0<r["rounds"]<=r["attempts"]==min(1536,r["rounds"]+50)
                and old.digest(r["digest"]) and old.digest(r["curve"]) and old.digest(h["digest"])
                and 0<=h["continued"]<=h["pairs"]<=h["nodes"] and 0<=r["shared"]<=h["nodes"]
                and 0<=r["auc"]<=1 and 0<=r["brier"]<=1 and r["loss"]>=0 and r["valid"]>=0,
                "Invalid pilot")
    return rows


def calculate(file,workers,replay,grid=GRID):
    from research.guarded247.search import same
    meta = old.plan()["meta"]
    saved = verify(file,grid) if replay else None
    if not replay and file.exists():
        raise FileExistsError(file)
    init()
    items = sorted([(t,j) for t in meta for j in range(3)],
                   key=lambda r:-meta[r[0]][r[1]]["n"][0]*meta[r[0]][r[1]]["width"])
    out = {}
    with ProcessPoolExecutor(max_workers=workers,initializer=init) as p:
        pending = {p.submit(fit,t,j,meta[t][j],grid):(t,j) for t,j in items}
        for job in as_completed(pending):
            t,j = pending[job]
            for m,r in job.result().items():
                if replay:
                    a = {**r,"cpu":saved[t,j,m]["cpu"]}
                    same(a,saved[t,j,m])
                out[t,j,m] = r
            print(len(out),t,j,flush=True)
    if not replay:
        old.save(file,b"".join(old.encode(out[t,j,m]) for t in sorted(meta) for j in range(3) for m in grid))
    print("Verified",len(verify(file,grid)),"development entries")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=4)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--build",action="store_true")
    group.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    file = OUT/"pilot.jsonl"
    if args.replay or args.build:
        calculate(file,args.workers,args.replay)
    else:
        print("Verified",len(verify(file)))
