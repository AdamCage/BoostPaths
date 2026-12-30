"""Two full passes, keeping both process clocks and one reproducible validation trace."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
from time import process_time_ns

import numpy as np
from threadpoolctl import threadpool_limits

from boostpaths.angle_paths import AnglePath
from boostpaths.capped_paths import model as z
from research.capped246 import ledger as l, libraries as lib, data
from research.horizon244 import search as previous


def parameters(meta):
    l.require(lib.SEED==l.SEED and lib.LIBS==l.LIBS and len(z.GRID)==l.N,"Grid mismatch")
    return {t:{name:lib.proposals(name,r["n"][0]) if name in l.LIBS else
               [z.settings(i,l.CAP,name) for i in range(l.N)] for name in l.MODES}
            for t,r in meta.items()}


def signature(meta):
    paths = ["results/245/manifest.json","env/regularization/uv.lock",
             "src/boostpaths/angle_paths/model.py","src/boostpaths/angle_paths/kernel.py",
             "src/boostpaths/horizon_paths/model.py","src/boostpaths/capped_paths/model.py",
             "src/boostpaths/capped_paths/__init__.py",
             *(f"research/capped246/{f}.py" for f in ("search","ledger","data","mot","extra","uci","libraries")),
             *(f"research/capped246/{f}.md" for f in ("plan","mot","extra","uci"))]
    paths += list(previous.old.signature()["files"])
    return dict(tasks=l.TASKS,modes=l.MODES,cap=l.CAP,seed=l.SEED,slots=l.N,meta=meta,
                files={p:l.hash_file(p) for p in paths},grid=parameters(meta))


def register():
    if l.PLAN.exists():
        raise FileExistsError(l.PLAN)
    meta = json.loads((l.CACHE/"meta.json").read_bytes())
    for name in l.TASKS:
        blocks = [np.load(data.BASE/f"{name}-{j}-{s}.npy",allow_pickle=False,mmap_mode="r")
                  for j in range(3) for s in ("x","y")]
        for j in range(3):
            a,b = blocks[2*j:2*j+2]
            m = meta[name]
            l.require(a.shape==(m["n"][j],m["width"]) and b.shape==(len(a),)
                      and int(b.sum())==m["positive"][j] and data.digest(a,b)==m["groups"][j],
                      "Unexpected measurement input")
    l.save(l.PLAN,l.encode(signature(meta)))
    print("Registered",l.hash_file(l.PLAN),flush=True)


def check():
    l.require(l.PLAN.read_bytes()==l.encode(signature(json.loads(l.PLAN.read_bytes())["meta"])),
              "Study or input stamp changed")
    return l.hash_file(l.PLAN)


def calibration(path,raw,y,prior,v,relay):
    start = process_time_ns()
    tables = z.components(path.rules_,path.values_) if relay else None
    parts = z.basis(path,v,tables) if relay else None
    x = z.design(raw,prior,parts)
    beta,r = z.solve(raw,y,x)
    if relay:
        out = z.compile_path(path,beta,tables)
    ns = process_time_ns()-start
    err = 0.
    if relay:
        err = float(np.max(np.abs(out.decision_function(v)-(raw+x@beta))))
    return dict(r,theta=beta.tolist(),error=err),ns


def fit(key,p,train,valid,cap=l.CAP):
    t,m,i = key
    a,b = train
    v,y = valid
    start = process_time_ns()
    if m in l.LIBS:
        native,curve = lib.train(m,p,a,b,v,y,cap)
        fitted = lib.wrap(m,native)
        kept = lib.count(m,native)
    else:
        fitted = native = AnglePath(**p).fit(a,b,eval_set=valid)
        curve = fitted.validation_curve_.tolist()
        kept = fitted.n_estimators_
    raw = fitted.decision_function(v)
    j = int(np.argmin(curve))
    prior = float(np.log(b.sum()/(len(b)-b.sum())))
    ns = process_time_ns()-start
    clock = dict(raw=ns)
    cal = {}
    for mode in (("global","relay") if m=="flat" else ("global",)):
        cal[mode],clock[mode] = calibration(fitted,raw,y,prior,v,mode=="relay")
    checked = float(np.logaddexp(0.,(1.-2.*y)*raw).mean())
    record = dict(key=list(key),params=p,curve=curve,rounds=j+1,kept=kept,
                  best=curve[j],checked=checked,hash=l.path_hash(curve),clock=[clock],
                  digest=data.digest(raw),prior=prior,cal=cal)
    return record,fitted,native


@lru_cache(maxsize=1)
def warm():
    rng = np.random.default_rng(l.SEED)
    a = rng.normal(size=(500,6))
    b = ((a[:,0]*a[:,1]+a[:,2])>0.).astype(np.int64)
    for m in l.MODES:
        p = lib.proposals(m,400)[0] if m in l.LIBS else z.settings(0,3,m)
        fit(("warm",m,0),p,(a[:400],b[:400]),(a[400:],b[400:]),3)


def init():
    global _limits
    _limits = threadpool_limits(limits=1)
    warm()


@lru_cache(maxsize=1)
def plan():
    return json.loads(l.PLAN.read_bytes())


def execute(k):
    t,m,i = k
    p = plan()["grid"][t][m][i]
    r = fit(k,p,data.part(t,0),data.part(t,1))[0]
    l.validate(r,plan(),False)
    return r


def same(a,b):
    def other(r):
        return {k:v for k,v in r.items() if k!="clock"}
    l.require(other(a)==other(b),f"Changed search path {a['key']}")


def cache(token,key,wave):
    return l.CACHE/token/(str(wave)+"-"+"-".join(map(str,key))+".json")


def calculate(workers,replay):
    token = check()
    old = l.verify_search() if replay else {}
    if not replay and l.TRIALS.exists():
        raise FileExistsError("Use --replay")
    (l.CACHE/token).mkdir(parents=True,exist_ok=True)
    total = {}
    init()
    with ProcessPoolExecutor(workers,initializer=init) as pool:
        for wave in range(1,2 if replay else 3):
            pending = {}
            def order(k):
                t,m,i = k
                index = l.MODES.index(m) if wave==1 else 4-l.MODES.index(m)
                return l.TASKS.index(t),i if wave==1 else 11-i,(index+i)%len(l.MODES)
            for k in sorted(l.keys(),key=order):
                p = cache(token,k,wave)
                if not replay and p.exists():
                    r = json.loads(p.read_bytes())
                    l.require(r["key"]==list(k),"Unexpected cached key")
                    l.validate(r,plan(),False)
                    total[wave,k] = r
                else:
                    pending[pool.submit(execute,k)] = k
            for f in as_completed(pending):
                k = pending[f]
                r = f.result()
                if replay:
                    same(r,old[k])
                elif wave==2:
                    same(r,total[1,k])
                if not replay:
                    p = cache(token,k,wave)
                    tmp = p.with_suffix(".partial")
                    tmp.write_bytes(l.encode(r))
                    tmp.replace(p)
                total[wave,k] = r
                print(len(total),wave,*k,r["rounds"],"CPU",round(r["clock"][0]["raw"]/1.e9,3),flush=True)
    l.require(token==check(),"Changed during training")
    if not replay:
        result = []
        for k in l.keys():
            a,b = total[1,k],total[2,k]
            same(a,b)
            r = dict(a,clock=a["clock"]+b["clock"])
            l.validate(r,plan())
            result.append(l.encode(r))
        l.save(l.TRIALS,b"".join(result))
    print("Verified",len(l.verify_search()),"trials",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    args = parser.add_mutually_exclusive_group()
    for flag in ("freeze","build","replay"):
        args.add_argument("--"+flag,action="store_true")
    parser.add_argument("--workers",type=int,default=4)
    a = parser.parse_args()
    if a.freeze:
        register()
    elif a.build or a.replay:
        calculate(a.workers,a.replay)
    else:
        print("Checked",check(),len(l.verify_search()))
