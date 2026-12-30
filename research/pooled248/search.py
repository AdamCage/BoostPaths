"""Fixed configurations, including matched slow first slots and ablation controls."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
import json
from time import process_time_ns

import numpy as np

from boostpaths.pooled_paths import PooledBoost
from research.guarded247 import search as old, ledger as previous
from research.guarded247.search import same,options
from research.pooled248 import data,pilot,regularize,ledger as l
from research.pooled248.ledger import require

VARIANTS = {
    "joint":{},"axis":{"mode":"axis"},"pooled":{"mode":"pooled"},"shared":{"mode":"shared"},
    "uncoupled":{"coupling":0.},"unbounded":{"logit_l2":0.},"cheap":{"exception":1.},
    "local":{"exception":0.},"rigid":{"mode":"rigid"},"delayed":{"mode":"delayed"}
}


def parameters(m,n,cap=l.CAP):
    if m not in l.NEW:
        p = old.parameters(m,n,cap)
        return [p[2],p[0],p[1]] if m in l.CORE else [p[2]]
    base = PooledBoost(n_estimators=cap,**VARIANTS[m]).get_params()
    if m!="joint":
        return [base]
    return [base,{**base,"learning_rate":.09,"l2":2.},
            {**base,"learning_rate":.12,"max_depth":6,"l2":2.}]


def signature(meta):
    files = [*previous.plan()["files"],"results/247/manifest.json","results/247/protocol.json",
             "results/247/validation.jsonl","results/247/evaluations.jsonl",
             "results/248/pilot.jsonl","results/248/regularize.jsonl",
             *(f"src/boostpaths/pooled_paths/{f}.py" for f in ("__init__","kernel","envelope","model")),
             *(f"research/pooled248/{f}.py" for f in ("search","ledger","data","uci","bench","pilot","regularize")),
             *(f"research/pooled248/{f}.md" for f in ("plan","uci","bench"))]
    grid = {t:[{m:parameters(m,i["n"][0]) for m in l.MODES} for i in r] for t,r in meta.items()}
    return dict(seed=l.SEED,modes=l.MODES,cap=l.CAP,rules=l.RULES,grid=grid,
                files={p:l.hash_file(p) for p in files},meta=meta)


def register():
    if l.PLAN.exists():
        raise FileExistsError(l.PLAN)
    l.OUT.mkdir(parents=True,exist_ok=True)
    meta = json.loads(data.META.read_bytes())
    require(len(meta)>=16 and sorted(meta)==sorted(t for module in data.modules() for t in module.TASKS),
            "Source list")
    pilot.verify(l.OUT/"pilot.jsonl")
    pilot.verify(regularize.FILE,regularize.GRID)
    require(not set(meta).intersection(previous.plan()["meta"]),"Source name repeated")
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
    if m not in l.NEW:
        return old.path(m,p,train,valid,cap)
    start = process_time_ns()
    model = PooledBoost(**p).fit(*train,eval_set=valid)
    raw = model.decision_function(valid[0])
    clock = process_time_ns()-start
    curve = model.validation_curve_.tolist()
    ix = int(np.argmin(curve))
    loss = float(np.logaddexp(0.,(1.-2.*valid[1])*raw).mean())
    return (dict(params=p,curve=curve,best=curve[ix],rounds=ix+1,kept=model.n_estimators_,
                 hash=l.path_hash(curve),checked=loss,digest=data.digest(raw)),model,model,raw,clock)


def select(values,rule,best):
    if rule=="mean":
        return (values[0]+values[1]+values[2])/3.
    return values[{"first":0,"standard":1,"best":best}[rule]]


def fit(key,params,train,valid,cap=l.CAP):
    t,j,m = key
    parts,models,native,scores,elapsed = zip(*(path(m,p,train,valid,cap) for p in params))
    best = int(np.argmin([r["best"] for r in parts]))
    decisions = {a:data.digest(select(scores,a,best)) for a in l.policies(m)}
    return (dict(key=list(key),paths=list(parts),best=best,decisions=decisions,
                 digest=data.digest(*scores),clock=[dict(train=list(elapsed))]),models,native)


@lru_cache(maxsize=1)
def init():
    old.init()
    pilot.init()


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


if __name__=="__main__":
    a = options()
    if a.freeze:
        register()
    elif a.build or a.replay:
        calculate(a.workers,a.replay)
    else:
        print("Checked",check(),len(l.verify_search()[1]))
