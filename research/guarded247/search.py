"""Lock all first-three settings, run validation, then freeze weights before external scoring."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
import json
from time import process_time_ns

import numpy as np
from threadpoolctl import threadpool_limits

from boostpaths.angle_paths import AnglePath
from boostpaths.guarded_paths import pool
from boostpaths.capped_paths.model import settings
from research.capped246 import libraries as lib
from research.canopy243 import run as old
from research.guarded247 import data, ledger as l
from research.guarded247.ledger import require


def parameters(m,n,cap=l.CAP):
    return lib.proposals(m,n)[:3] if m in l.LIBS else [settings(i,cap,m) for i in range(3)]


def signature(meta):
    files = [*old.signature()["files"],"results/246/manifest.json",
             "src/boostpaths/angle_paths/model.py","src/boostpaths/angle_paths/kernel.py",
             "src/boostpaths/horizon_paths/model.py","src/boostpaths/capped_paths/model.py",
             "research/capped246/libraries.py","research/capped246/ledger.py","research/capped246/data.py",
             *(f"src/boostpaths/guarded_paths/{f}.py" for f in ("__init__","pool","model")),
             *(f"research/guarded247/{f}.py" for f in ("search","ledger","data","uci","bench","panels")),
             *(f"research/guarded247/{f}.md" for f in ("plan","uci","bench","panels"))]
    grid = {t:[{m:parameters(m,i["n"][0]) for m in l.MODES} for i in r] for t,r in meta.items()}
    return dict(seed=l.SEED,modes=l.MODES,cap=l.CAP,rules=l.RULES,grid=grid,
                files={p:l.hash_file(p) for p in files},meta=meta)


def register():
    if l.PLAN.exists():
        raise FileExistsError(l.PLAN)
    l.OUT.mkdir(parents=True,exist_ok=True)
    meta = json.loads(data.META.read_bytes())
    require(len(meta)>=18 and sorted(meta)==sorted(t for module in data.modules() for t in module.TASKS),
            "Source list")
    for t,items in meta.items():
        for j,info in enumerate(items):
            for z in range(3):
                x,y = data.part(t,j,z,info)
                require(data.fieldmap(t,x.shape[1])==info["groups_x"] and
                        len(x)==len(y)==info["n"][z] and int(y.sum())==info["positive"][z]
                        and x.shape[1]==info["width"],"Array dimensions")
    l.save(l.PLAN,l.encode(signature(meta)))
    print("Registered",len(meta),len(l.keys(l.plan())),l.hash_file(l.PLAN))


def check():
    doc = l.plan()
    require(l.PLAN.read_bytes()==l.encode(signature(doc["meta"])),"Invalid signature")
    return l.hash_file(l.PLAN)


def path(m,p,train,valid,cap):
    start = process_time_ns()
    if m in l.LIBS:
        native,curve = lib.train(m,p,*train,*valid,cap)
        fitted = lib.wrap(m,native)
        kept = lib.count(m,native)
    else:
        fitted = native = AnglePath(**p).fit(*train,eval_set=valid)
        curve = fitted.validation_curve_.tolist()
        kept = fitted.n_estimators_
    raw = fitted.decision_function(valid[0])
    index = int(np.argmin(curve))
    clock = process_time_ns()-start
    return (dict(params=p,curve=curve,best=curve[index],rounds=index+1,kept=kept,
                 hash=l.path_hash(curve),checked=pool._loss(valid[1],raw),
                 digest=data.digest(raw)),fitted,native,raw,clock)


def combine(f,w):
    return sum(f[:,i]*a for i,a in enumerate(w) if a>0.)


def weights(f,y,parts):
    k = pool.default_pairs(y)
    heavy = min(2*k,int(y.sum()),len(y)-int(y.sum()))
    corners = np.eye(3).tolist()
    prices = [pool.characterize(f,y,w,k)[1] for w in corners]
    fixed = dict(first=corners[0],best=corners[int(np.argmin([r["best"] for r in parts]))],
                 mean=[1./3]*3,hard=corners[int(np.argmin(prices))])
    entries,ns = {},{}
    for rule in l.RULES:
        if rule in fixed:
            w = fixed[rule]
            info = {}
        else:
            count = dict(guard=k,stack=0,free=2*k,double=heavy)[rule]
            start = process_time_ns()
            sol = pool.solve(f,y,count,paired=rule!="free")
            ns[rule] = process_time_ns()-start
            w = list(sol.weights)
            info = dict(lower=sol.lower,rays=sol.rays)
        clean,worst,ids = pool.characterize(f,y,w,k)
        free = pool.characterize(f,y,w,2*k,paired=False)[1]
        strong = pool.characterize(f,y,w,heavy)[1]
        entries[rule] = dict(weights=w,clean=clean,worst=worst,free=free,strong=strong,
                             edits=len(ids),digest=data.digest(combine(f,w)),
                             cost=clean if rule in fixed else sol.worst,**info)
    return k,prices,entries,ns


def fit(key,params,train,valid,cap=l.CAP):
    _,_,m = key
    parts,models,native,scores,elapsed = zip(*(path(m,p,train,valid,cap) for p in params))
    f = np.column_stack(scores)
    k,prices,entries,ns = weights(f,valid[1],parts)
    return (dict(key=list(key),paths=list(parts),k=k,pools=entries,vertices=prices,
                 digest=data.digest(f),clock=[dict(train=list(elapsed),pool=ns)]),models,native,f)


def same(a,b):
    def stable(entry):
        return {k:v for k,v in entry.items() if k!="clock"}
    require(stable(a)==stable(b),"Different validation or coefficients "+str(a["key"]))


@lru_cache(maxsize=1)
def init():
    global _limits
    _limits = threadpool_limits(limits=1)
    rng = np.random.default_rng(l.SEED)
    a = rng.normal(size=(500,6))
    b = ((a[:,0]*a[:,1]+a[:,2])>0.).astype(np.int64)
    for m in l.MODES:
        path(m,parameters(m,400,3)[0],(a[:400],b[:400]),(a[400:],b[400:]),3)
    pool.solve(a[:100,:3],b[:100])


def job(k,grid,info):
    t,j,_ = k
    return fit(k,grid,data.part(t,j,0,info),data.part(t,j,1,info))[0]


def execute(keys,worker,task,validate,folder,workers,saved=None):
    """Reusable crash-safe scheduling. A replay always executes every job."""
    results = {}
    folder.mkdir(exist_ok=True,parents=True)
    init()
    with ProcessPoolExecutor(max_workers=workers,initializer=init) as p:
        live = {}
        for k in keys:
            dest = folder/("-".join(map(str,k))+".json")
            if saved is None and dest.exists():
                row = json.loads(dest.read_bytes())
                require(row["key"]==list(k),"Cache key")
                validate(row)
                results[k] = row
            else:
                live[p.submit(worker,k,*task(k))] = k,dest
        for future in as_completed(live):
            k,dest = live[future]
            row = json.loads(l.encode(future.result()))
            require(row["key"]==list(k),"Job identity")
            validate(row)
            if saved is None:
                tmp = dest.with_suffix(".partial")
                tmp.write_bytes(l.encode(row))
                tmp.replace(dest)
            else:
                same(row,saved[k])
            results[k] = row
            print(len(results),*k,round(sum(row["clock"][0]["train"])*1.e-9,3),flush=True)
    return results


def order(doc,reverse=False):
    def cost(key):
        t,j,m = key
        a = doc["meta"][t][j]
        rank = l.MODES.index(m)
        return (-a["n"][0]*a["width"],t,j,-rank if reverse else rank)
    return sorted(l.keys(doc),key=cost)


def calculate(workers,replay):
    token = check()
    doc = l.plan()
    saved = l.verify_search()[1] if replay else None
    if not replay and l.TRIALS.exists():
        raise FileExistsError("Use --replay")
    def args(k):
        t,j,m = k
        return doc["grid"][t][j][m],doc["meta"][t][j]
    result = execute(order(doc),job,args,lambda r:l.validate(r,doc),l.CACHE/token,workers,saved)
    require(check()==token,"Changed protocol")
    if not replay:
        l.save(l.TRIALS,b"".join(l.encode(result[k]) for k in l.keys(doc)))
    print("Verified",len(l.verify_search()[1]),"validation jobs",flush=True)


def options():
    p = argparse.ArgumentParser()
    args = p.add_mutually_exclusive_group()
    for flag in ("freeze","build","replay"):
        args.add_argument("--"+flag,action="store_true")
    p.add_argument("--workers",type=int,default=4)
    return p.parse_args()


if __name__=="__main__":
    a = options()
    if a.freeze:
        register()
    elif a.build or a.replay:
        calculate(a.workers,a.replay)
    else:
        print("Checked",check(),len(l.verify_search()[1]))
