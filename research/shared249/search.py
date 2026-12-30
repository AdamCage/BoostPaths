"""Registered search with separate CPU measurements of complete trajectories."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
import json
from time import process_time_ns

import numpy as np

from boostpaths.shared_paths import SharedBoost
from research.capped246 import libraries as lib
from research.pooled248 import search as old, ledger as previous
from research.pooled248.search import same,options
from research.shared249 import data, identity, ledger as l
from research.shared249.ledger import require


def parameters(m,n,cap=l.CAP):
    if m=="joint":
        return old.parameters(m,n,cap)[:1]
    if m in l.LIBS:
        choices = lib.proposals(m,n)
        return [choices[i] for i in (2,0,1,3,4,5)]
    if m=="untethered":
        return [SharedBoost(n_estimators=cap,logit_l2=0.).get_params()]
    if m!="shared":
        return [SharedBoost(n_estimators=cap,mode=m).get_params()]
    return [SharedBoost(n_estimators=cap,max_depth=d,learning_rate=rate,l2=reg).get_params()
            for d,rate,reg in ((8,.05,6.),(8,.09,2.),(6,.12,2.),
                               (4,.07,6.),(6,.07,3.),(3,.1,1.))]


def signature(meta):
    files = [*previous.plan()["files"],"results/248/manifest.json","results/248/protocol.json",
             "research/shared249/identity.py","results/249/identity.jsonl",
             *(f"src/boostpaths/shared_paths/{f}.py" for f in ("__init__","kernel","model")),
             *(f"research/shared249/{f}.py" for f in ("search","ledger","data","uci","bench","extra","budget","scale")),
             *(f"research/shared249/{f}.md" for f in ("plan","uci","bench","extra"))]
    grid = {t:[{m:parameters(m,i["n"][0]) for m in l.MODES} for i in r] for t,r in meta.items()}
    return dict(seed=l.SEED,modes=l.MODES,cap=l.CAP,rules=l.RULES,grid=grid,
                files={p:l.hash_file(p) for p in files},meta=meta,slots=l.SLOTS,floor=l.FLOOR)


def register():
    if l.PLAN.exists():
        raise FileExistsError(l.PLAN)
    l.OUT.mkdir(parents=True,exist_ok=True)
    meta = json.loads(data.META.read_bytes())
    require(len(meta)>=18 and sorted(meta)==sorted(t for module in data.modules() for t in module.TASKS),
            "Source list")
    identity.verify()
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
    if m in (*l.LIBS,"joint"):
        return old.path(m,p,train,valid,cap)
    start = process_time_ns()
    model = SharedBoost(**p).fit(*train,eval_set=valid)
    raw = model.decision_function(valid[0])
    curve = model.validation_curve_.tolist()
    ix = int(np.argmin(curve))
    clock = process_time_ns()-start
    loss = float(np.logaddexp(0.,(1.-2.*valid[1])*raw).mean())
    return (dict(params=p,curve=curve,best=curve[ix],rounds=ix+1,kept=model.n_estimators_,
                 hash=l.path_hash(curve),checked=loss,digest=data.digest(raw)),model,model,raw,clock)


@lru_cache(maxsize=1)
def init():
    old.init()
    rng = np.random.default_rng(l.SEED)
    a = rng.normal(size=(500,6))
    b = ((a[:,0]*a[:,1]+a[:,2])>0.).astype(np.int64)
    for m in ("shared","common","selective","scout"):
        path(m,parameters(m,400,3)[0],(a[:400],b[:400]),(a[400:],b[400:]),3)


def job(k,grid,info):
    t,j,m = k
    train,valid = (data.part(t,j,z,info) for z in range(2))
    parts,elapsed = [],[]
    for p in grid:
        item,model,native,raw,ns = path(m,p,train,valid,l.CAP)
        parts.append(item)
        elapsed.append(ns)
        del model,native,raw
    return dict(key=list(k),paths=parts,digest=l.signature(parts),best=int(np.argmin([r["best"] for r in parts])),
                clock=[dict(train=elapsed)])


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
    first = execute(order(doc),job,args,lambda r:l.validate(r,doc),l.CACHE/token/"a",workers,saved)
    second = execute(order(doc,True),job,args,lambda r:l.validate(r,doc),l.CACHE/token/"b",workers,saved)
    for k in first:
        same(first[k],second[k])
        first[k]["clock"].extend(second[k]["clock"])
    require(check()==token,"Changed protocol")
    if not replay:
        l.save(l.TRIALS,b"".join(l.encode(first[k]) for k in l.keys(doc)))
    print("Verified",len(l.verify_search()[1]),"double validation jobs",flush=True)


if __name__=="__main__":
    a = options()
    if a.freeze:
        register()
    elif a.build or a.replay:
        calculate(a.workers,a.replay)
    else:
        print("Checked",check(),len(l.verify_search()[1]))
