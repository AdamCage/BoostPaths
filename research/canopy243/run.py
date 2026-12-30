"""243. Local Boolean gates at scale. Entry point from the project root."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from functools import lru_cache
import json
from pathlib import Path
from time import process_time_ns

from research.canopy243 import race, data
from research.external101 import run as match
from research.shift239 import panel
from research.time073.budget import metrics
from boostpaths.canopy_paths import CanopyBoost
from boostpaths.canopy_paths.model import MODES

import numpy as np
import pandas as pd


source = race.search.source
LIBS = race.search.seal.LIBS
ALL = (*MODES,*LIBS)
OUT = Path("results/243")
CAP = 384
START = 239011
SETTINGS = (dict(max_depth=6,learning_rate=.12),dict(max_depth=8,learning_rate=.09))
CASES = [(t,s) for t in ("year","sgemm","cook") for s in data.SEEDS]+[
    ("jannis",START+i) for i in range(10)]
FIELDS = ("logloss","auc","brier","fraction90","half_top3","mask_win",
          "cpu","predict","explain","rounds")
STATS = ("axis","corner","xor","offered","anchor_rows","edits","rebuild","margin")


def signature():
    files = ("research/shift239/panel.py","research/shift239/inputs.py",
             "research/cpu202/search.py","research/hybrid071/baselines.py",
             "research/search083/run.py","research/validation078/bench.py",
             "research/holdout100/bench.py","research/time073/budget.py",
             "research/joint115/run.py","research/hybrid071/run.py",
             "research/external101/run.py","research/explain079/attribution.py",
             "results/242/manifest.json","env/regularization/uv.lock",
             "src/boostpaths/direction_kernel.py","research/canopy243/plan.md",
             *(f"research/canopy243/{f}.py" for f in ("run","data","race")),
             *(f"src/boostpaths/canopy_paths/{f}.py" for f in ("__init__","kernel","model","explain")))
    return dict(cases=list(map(list,CASES)),models=list(ALL),settings=list(SETTINGS),
                cap=CAP,primary="canopy",statistics=list(STATS),files={f:source.hash_file(f) for f in files})


@lru_cache(maxsize=1)
def warm():
    rng = np.random.default_rng(72)
    x = rng.normal(size=(320,6))
    y = (x[:,2]*x[:,1]>0.).astype(np.int64)
    m = CanopyBoost(n_estimators=3).fit(x[:256],y[:256],eval_set=(x[256:],y[256:]))
    m.decision_function(x[:16])
    m.explain(x[:4],reference=x[5])
    for name in LIBS:
        race.search.train(name,race.proposal(name,256,243011,0),x[:256],y[:256],3,
                          (x[256:],y[256:]),[])


def candidate(name, x, y, tr, va):
    start = process_time_ns()
    a,b,valid = x[tr],y[tr],(x[va],y[va])
    trials = []
    for option in SETTINGS:
        m = CanopyBoost(n_estimators=CAP,mode=name,**option).fit(a,b,eval_set=valid)
        trial = race._trial(m.get_params(),m.validation_curve_,CAP)
        if trial["rounds"]!=m.n_estimators_:
            raise ValueError("Inner selection changed")
        trials.append(trial)
    index = min(range(len(trials)),key=lambda i:trials[i]["loss"])
    best = trials[index]
    m = CanopyBoost(n_estimators=best["rounds"],mode=name,**SETTINGS[index]).fit(x,y)
    ns = process_time_ns()-start
    stats = dict(zip(STATS,m.counts_.sum(axis=0).tolist(),strict=True))
    for k in STATS[:-1]:
        stats[k] = int(stats[k])
    kinds = m.rules_[:,:,4]
    split = kinds>=0
    stats["below"] = int(np.sum((kinds[:,1:]>=0)&(kinds[:,1:]!=12)))
    stats["roots"] = int(np.sum((kinds[:,0]>=0)&(kinds[:,0]!=12)))
    stats["continued"] = int(np.sum((kinds[:,:kinds.shape[1]//2]!=12)&
                                  (split[:,1::2]|split[:,2::2])))
    if int(split.sum())!=sum(stats[k] for k in STATS[:3]):
        raise ValueError("Split counts")
    details = race._summary(trials,index,[1])
    details.update(stats=stats,structure_hash=source.digest(m.rules_,m.values_,*m.thresholds_))
    return m,details,dict(full_ns=ns)


def scores(model, pack, task, exact):
    x,_,test,yt,_,_,groups = pack
    start = process_time_ns()
    raw = model.decision_function(test)
    times = dict(predict_ns=process_time_ns()-start)
    out = metrics(raw,yt)
    d = match.design(task,x,test,groups)
    start = process_time_ns()
    sample = test[:32]
    f,base,halves = match.a.contributions(model.decision_function,sample,x,d)
    np.testing.assert_allclose(f,raw[:32],rtol=0.,atol=1.e-8)
    phi = halves.mean(axis=1)
    sizes,active = match.compactness(phi)
    changes = match.a.deletion(model.decision_function,f,sample,x,d,phi)
    points,_,_ = match.a.mask_scores(changes)
    attr = dict(size_sum=sizes,active=active,top=match.triples(phi).tolist(),
                half_hits=match.agreement(match.triples(halves[:,0]),match.triples(halves[:,1]))[0],
                mask_points=round(4096*points),
                hash=source.digest(f,base,halves,changes),
                design=source.digest(sample,x[d.background],x[d.reserve],d.orders,d.random),
                error=float(np.max(np.abs(halves.sum(axis=2)+base.mean()-f[:,None]))))
    times["explain_ns"] = process_time_ns()-start
    if exact:
        start = process_time_ns()
        values,errors = [],[]
        for row,ref in zip(x[d.background],base,strict=True):
            z,ex = model.explain(sample,reference=row,groups=groups)
            errors.extend([abs(z-ref),np.max(np.abs(z+ex.sum(axis=1)-f))])
            values.append(ex)
        times["exact_ns"] = process_time_ns()-start
        mean = np.mean(values,axis=0)
        attr.update(native_size=match.compactness(mean)[0],native_hash=source.digest(mean),
                    native_error=float(max(errors)),native_top=match.triples(mean).tolist())
    if max(attr["error"],attr.get("native_error",0.))>1.e-8:
        raise ValueError("Inconsistent explanations")
    return dict(**out,attribution=attr),times


def fit(key,target,replay):
    t,s,name = key
    pack,meta = panel.load(t,s-START) if t=="jannis" else data.load(t,s)
    x,y,_,_,tr,va,_ = pack
    warm()
    if name in MODES:
        model,details,ledger = candidate(name,x,y,tr,va)
    else:
        model,details,ledger = race.race(name,s,x,y,tr,va,CAP,target,replay)
        if replay is None:
            race.audit(name,s,len(tr),CAP,target,details,ledger)
    record,clock = scores(model,pack,t,name in MODES)
    return json.loads(source.encode(dict(task=t,seed=s,model=name,meta=meta,details=details,
                                         **record,cpu=dict(**clock,**ledger))))


def keys():
    return [(t,s,m) for t,s in CASES for m in ALL]


def tables(rows):
    by_key = dict(zip(keys(),rows,strict=True))
    points,budgets,gates,agreement = [],[],[],[]
    for (t,s,m),r in by_key.items():
        d,c,e,z = r["details"],r["cpu"],r["attribution"],r["meta"]
        own = by_key[t,s,"canopy"]
        if ((t,s,m)!=(r["task"],r["seed"],r["model"]) or z!=own["meta"] or
                e["design"]!=own["attribution"]["design"] or z["overlap"]):
            raise ValueError("Unmatched input")
        if m in LIBS:
            target = own["cpu"]["full_ns"]
            met = race.audit(m,s,z["n_inner"],CAP,target,d,c)
            budgets.append(dict(task=t,seed=s,model=m,trials=len(d["trials"]),
                                refits=len(d["refits"]),target=target/1e9,cost=c["cost_ns"]/1e9,
                                ratio=c["cost_ns"]/target,met=met,full=c["full_ns"]/1e9))
        else:
            a = d["stats"]
            if a["edits"]>a["rebuild"] or a["corner"]+a["xor"]!=a["roots"]+a["below"]:
                raise ValueError("Correction counts")
            gates.append(dict(task=t,seed=s,model=m,**a,native_error=e["native_error"],
                              native_time=c["exact_ns"]/1e9,native_size=e["native_size"]/(32*z["groups"])))
        points.append(dict(task=t,seed=s,model=m,logloss=r["logloss"],brier=r["brier"],auc=r["auc"],
                           fraction90=e["size_sum"]/(32*z["groups"]),half_top3=e["half_hits"]/96,
                           mask_win=e["mask_points"]/4096,cpu=c["full_ns"]/1e9,predict=c["predict_ns"]/1e9,
                           explain=c["explain_ns"]/1e9,rounds=d["rounds"][0],choice=d["indices"][0]))
        if t!="jannis" and s==data.SEEDS[1]:
            before = by_key[t,data.SEEDS[0],m]
            if e["design"]!=before["attribution"]["design"] or z["data_hash"]!=before["meta"]["data_hash"]:
                raise ValueError("Changed background across validation splits")
            for label in (("top","native_top") if m in MODES else ("top",)):
                hits,signed,_,_ = match.agreement(before["attribution"][label],e[label])
                agreement.append(dict(task=t,model=m,kind=label,top3=hits/96,signed=signed/96))
    folds = pd.DataFrame(points)
    tasks = folds.groupby(["task","model"],as_index=False)[list(FIELDS)].mean()
    tasks["rank"] = tasks.groupby("task").logloss.rank()
    means = tasks[tasks.task!="jannis"].groupby("model",as_index=False)[[*FIELDS,"rank"]].mean()
    return dict(folds=folds,tasks=tasks,means=means,gates=pd.DataFrame(gates),
                budget=pd.DataFrame(budgets),stability=pd.DataFrame(agreement))


def calculate(pool, saved, cache, workers):
    # A library receives the observed cost of the primary model alone.
    # No held-out scores enter scheduling or selection.
    done,active = {},{}
    pending = sorted(keys(),key=lambda k:(k[0]!="year",k[2]!="canopy",k[0]!="jannis"))
    while pending or active:
        again = False
        for key in pending.copy():
            t,s,m = key
            if m in LIBS and not saved and (t,s,"canopy") not in done:
                continue
            if len(active)>=workers:
                break
            pending.remove(key)
            target,replay = None,None
            if m in LIBS:
                target = (saved or done)[t,s,"canopy"]["cpu"]["full_ns"]
                if saved:
                    record = saved[key]["details"]
                    replay = len(record["trials"]),record["refits"]
            path = cache/("%s-%s-%s.json"%key)
            if not saved and path.exists():
                done[key] = json.loads(path.read_bytes())
                again = True
                continue
            active[pool.submit(fit,key,target,replay)] = key,path
        if again:
            continue
        ready,_ = wait(active,return_when=FIRST_COMPLETED)
        for future in ready:
            key,path = active.pop(future)
            row = future.result()
            if saved:
                for field in sorted(set(row)|set(saved[key])):
                    if field!="cpu" and row[field]!=saved[key][field]:
                        raise ValueError(("Replay",key,field))
            else:
                tmp = path.with_suffix(".partial")
                tmp.write_bytes(source.encode(row))
                tmp.replace(path)
            done[key] = row
            print(len(done),*key,"CPU",round(row["cpu"]["full_ns"]/1e9,2),flush=True)
    return [done[k] for k in keys()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("freeze","build","replay"):
        mode.add_argument("--"+flag,action="store_true")
    parser.add_argument("--workers",type=int,default=10)
    args = parser.parse_args()
    protocol = OUT/"protocol.json"
    journal = OUT/"runs.jsonl"
    stamp = signature()
    if args.freeze:
        OUT.mkdir(exist_ok=True,parents=True)
        with protocol.open("xb") as f:
            f.write(source.encode(stamp))
        return
    if json.loads(protocol.read_bytes())!=stamp:
        raise ValueError("Protocol changed")
    if args.build and journal.exists():
        raise FileExistsError("Use --replay")
    saved = {} if args.build else dict(zip(keys(),map(json.loads,journal.read_bytes().splitlines()),strict=True))
    if args.build or args.replay:
        cache = Path("outputs/canopy243")/source.hash_file(protocol)
        if args.build:
            cache.mkdir(exist_ok=True,parents=True)
        warm()
        with ProcessPoolExecutor(args.workers) as pool:
            rows = calculate(pool,saved,cache,args.workers)
        if stamp!=signature():
            raise ValueError("Source change")
        if args.build:
            tables(rows)
            with journal.open("xb") as f:
                f.write(b"".join(map(source.encode,rows)))
        else:
            print("Replicated",len(rows),"fits excluding clocks")
    frames = tables(list(map(json.loads,journal.read_bytes().splitlines())))
    for name,frame in frames.items():
        path = OUT/(name+".csv")
        blob = frame.to_csv(index=False,float_format="%.12g",lineterminator="\n").encode()
        if args.build:
            path.write_bytes(blob)
        elif blob!=path.read_bytes():
            raise ValueError("Different "+name)
    print(frames["means"].round(6).to_string(index=False))


if __name__=="__main__":
    main()
