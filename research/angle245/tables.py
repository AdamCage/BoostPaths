"""Reconstruct search, matched comparisons and explanations using python -BS."""
import csv
from math import isfinite
from pathlib import Path
from statistics import mean
import sys

if __name__=="__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

from research.angle245 import audit, decisions as d
from research.angle245.decisions import (OUT, TASKS, CASES, NEW, PANELS, MODELS, OWN, LIBS,
                                         require)
from research.horizon244 import tables as g

TRANSFER = tuple(t for t,_ in NEW)
RIVALS = ("jump","flat","canopy",*LIBS)
METRICS = ("logloss","auc","brier","rounds","validation","search","refit","cpu","predict",
           "permutation",*g.QUALITY)
TOL = 1.e-12


def sources(task):
    return {"main":TASKS,"transfer":TRANSFER}.get(task,(task,))


def reduce_by_task(rows,fields,panels,models):
    for task in panels:
        for m in models:
            block = [r for r in rows if r["task"] in sources(task) and r["model"]==m]
            row = dict(task=task,model=m,n=len(block))
            for name in fields:
                row[name] = mean(mean(r[name] for r in block if r["task"]==t)
                                 for t in sources(task))
            row["max_error"] = max(r["error"] for r in block)
            row["at_cap"] = sum(r["rounds"]==1536 for r in block)
            yield row


def measured(k,search,trials,meta,available,pool,fits):
    t,s,m,a = k
    fit,z = fits[k],meta[t,s]
    score,clock = fit["scores"],fit["ns"]
    r = dict(task=t,seed=s,model=m,meta=z,**score)
    exact = g._exact(t,s,m,r,fit["game"])
    common = dict(task=t,seed=s,model=m,slot=a,origin=244 if k in available else 245,
                  trials=trials,rounds=fit["rounds"],validation=pool[k]["trial"]["loss"],
                  logloss=r["logloss"],auc=r["auc"],brier=r["brier"],search=search/1.e9,
                  refit=clock["refit_ns"]/1.e9,cpu=(search+clock["refit_ns"])/1.e9,
                  predict=clock["predict_ns"]/1.e9,permutation=clock["explain_ns"]/1.e9,
                  exact4="" if m in LIBS else clock["exact_ns"]/1.e9,
                  audit8="" if k in available else clock["game_ns"]/1.e9)
    return dict(**common,**{j:exact[j] for j in (*g.QUALITY,"error","vertices")})


def validation(pool):
    for (t,s,m,slot),r in sorted(pool.items()):
        a = r["trial"]
        origin = 244 if (t,s) in CASES and (m in LIBS or (m in d.LEAF and slot in "AB")) else 245
        yield dict(task=t,seed=s,model=m,slot=slot,origin=origin,validation=a["loss"],
                   rounds=a["rounds"],evaluated=a["evaluated"],cpu=r["ns"]/1.e9)


def effects(t,s,m,target,values):
    b,c,x,e = (values[a] for a in "BCDE")
    return dict(task=t,seed=s,model=m,measure=target,B=b,C=c,D=x,E=e,
                rate_l2_2=x-b,rate_l2_6=e-c,l2_fast=c-b,l2_slow=e-x,
                interaction=(e-c)-(x-b))


def factorial(pool,fits):
    for t,s in CASES:
        for m in ("axis","canopy"):
            yield effects(t,s,m,"validation",
                          {a:pool[t,s,m,a]["trial"]["loss"] for a in "BCDE"})
            if t=="year":
                yield effects(t,s,m,"test",{a:fits[t,s,m,a]["scores"]["logloss"] for a in "BCDE"})


def comparisons(summary,old):
    index = {(r["task"],r["model"]):r["logloss"] for r in summary}
    before = mean(old[t,s,"canopy"]["logloss"] for t,s in CASES if t=="year")
    for m in RIVALS:
        z = {t:index[t,"angle"]-index[t,m] for t in (*TASKS,"main","jannis",*TRANSFER,"transfer")}
        count = sum(z[t]<-TOL for t in TASKS)
        library = m in LIBS
        gap = before-index["year",m] if library else None
        yield dict(rival=m,**z,wins=count,passes=int(count>=2 and z["main"]<-TOL),
                   previous_year=gap if library else "",
                   year_closer=int(abs(z["year"])<abs(gap)-TOL) if library else "",
                   year_improved=int(z["year"]<gap-TOL) if library else "")


def topology(fits,picks):
    for k in sorted(fits):
        t,s,m,slot = k
        if m not in OWN:
            continue
        tree = fits[k]["tree"]["stats"]
        joint = tree["corner"]+tree["xor"]
        count = tree["axis"]+joint
        a = {name:tree.get(name,"") for name in (*audit.STATS,"roots","below","continued",
                                                  "price","gain","norm")}
        yield dict(task=t,seed=s,model=m,slot=slot,selected=int(tuple(picks[k[:3]]["key"])==k),
                   rounds=fits[k]["rounds"],**a,share=joint/count if count else 0.,
                   per_pair=tree["price"]/joint if joint and m in d.BRANCH else "",
                   continued_share=tree["continued"]/joint if joint else "")


def agreement(picks,fits):
    for task in TASKS:
        for m in MODELS:
            a,b = [fits[tuple(picks[t,s,m]["key"])] for t,s in CASES if t==task]
            u,v = g.common(a["game"]["top"],b["game"]["top"])
            yield dict(task=task,model=m,same_predictions=int(a["scores"]["pred_hash"]==
                       b["scores"]["pred_hash"]),overlap=u/96,signed_overlap=v/96)


def differences(summary):
    """Simultaneous consequences of the two families. No new fits or variance model."""
    from itertools import combinations
    loss = {(r["task"],r["model"]):r["logloss"] for r in summary}
    for panel in ("development","paired"):
        groups = {}
        with (OUT/(panel+".csv")).open("r",encoding="utf-8") as file:
            for r in csv.DictReader(file):
                groups.setdefault((r["task"],r["block"]),{})[r["rival"]] = r
        for (t,b),rows in groups.items():
            for i,j in combinations(RIVALS,2):
                a,z = rows[i],rows[j]
                # loss_i - loss_j = (angle - loss_j) - (angle - loss_i).
                # Outward allowance for rounding of the 12-digit CSV endpoints.
                delta = loss[t,i]-loss[t,j]
                require(abs(delta-(float(z["delta"])-float(a["delta"])))<2.e-11,"Contrast identity")
                r = dict(task=t,block=b,model=i,rival=j,delta=delta)
                for label in ("adj","loo_"):
                    lo,hi = label+"low",label+"high"
                    require(max(abs(float(d[k])) for d in (a,z) for k in (lo,hi))<1.,"Precision range")
                    r[lo] = float(z[lo])-float(a[hi])-2.e-11
                    r[hi] = float(z[hi])-float(a[lo])+2.e-11
                    require(r[lo]<=delta<=r[hi],"Contrast range")
                yield r


def tables():
    old,pool,available,picks,fits,meta = audit.read()
    check_sidecar(picks,fits)
    rows = [measured(tuple(p["key"]),p["search_ns"],len(p["slots"]),meta,available,pool,fits)
            for p in picks.values()]
    summary = list(reduce_by_task(rows,METRICS,(*TASKS,"main","jannis",*TRANSFER,"transfer"),MODELS))
    fixed = [measured(k,pool[k]["ns"],1,meta,available,pool,fits)
             for k in sorted(fits) if k[0] in TASKS and k[2] in OWN and
             (k[-1]=="E" or (k[0]=="year" and k[2] in ("axis","canopy") and k[-1] in "BCD"))]
    grid = list(reduce_by_task([r for r in fixed if r["slot"]=="E"],METRICS,(*TASKS,"main"),OWN))
    require((len(rows),len(fixed),len(summary),len(grid))==(198,60,88,32),"Coverage")
    return dict(trials=list(validation(pool)),folds=rows,summary=summary,
                contrasts=list(comparisons(summary,old)),factorial=list(factorial(pool,fits)),
                fixed=fixed,fixed_summary=grid,gates=list(topology(fits,picks)),
                stability=list(agreement(picks,fits)),indirect=list(differences(summary)))


def check_sidecar(picks,fits):
    import json
    from research.canopy243.check import _sorted, _nat
    records = json.loads((OUT/"development.json").read_bytes(),object_pairs_hook=_sorted)
    keys = [(t,s,m) for t,s in CASES if t in TASKS for m in ("angle",*RIVALS)]
    for k,r in zip(keys,records,strict=True):
        job = tuple(picks[k]["key"])
        fit = fits[job]
        scores = {a:fit["scores"][a] for a in ("pred_hash","auc","brier","logloss")}
        if k[2] in OWN:
            scores["structure_hash"] = fit["tree"]["structure_hash"]
        require(_nat(r["ns"]) and r==dict(key=list(job),ns=r["ns"],**scores),k,"Additional refit")


def paired(summary,*,development=False):
    loss = {(r["task"],r["model"]):r["logloss"] for r in summary}
    groups = (("nino","month",18,27417),("nino","quarter",6,27417),("video","component",3634,27158))
    if development:
        groups = (("year","profile",51609,51630),("sgemm","row",48320,48320),
                  ("cook","neighborhood",55,44827))
    path = OUT/("development.csv" if development else "paired.csv")
    with path.open("r",encoding="utf-8") as file:
        expected = [(t,b,j,n,m) for t,b,j,n in groups for m in RIVALS]
        for (t,b,j,n,m),row in zip(expected,csv.DictReader(file),strict=True):
            require((t,b,"angle",m,j,n)==(row["task"],row["block"],row["model"],row["rival"],
                                          int(row["clusters"]),int(row["n"])),"Cluster design")
            z = tuple(int(row[k]) for k in ("wins","ties","losses"))
            require(min(z)>=0 and sum(z)==j,"Blocks")
            delta = float(row["delta"])
            require(abs(delta-(loss[t,"angle"]-loss[t,m]))<=1.e-11,"Paired loss")
            lo,hi,left,right,se = (float(row[k]) for k in ("low","high","adjlow","adjhigh","se"))
            require(left<=lo<=delta<=hi<=right and se>=0 and isfinite(se)
                    and max(abs(lo+hi-2*delta),abs(left+right-2*delta))<1.e-10
                    and float(row["loo_low"])-1.e-11<=delta<=float(row["loo_high"])+1.e-11,
                    "Intervals or cluster deletion")


def verify(build=False):
    data = tables()
    paired(data["summary"])
    paired(data["summary"],development=True)
    for name,rows in data.items():
        path = OUT/(name+".csv")
        blob = g.encode(rows)
        if build:
            with path.open("xb") as f:
                f.write(blob)
        require(path.read_bytes()==blob,"Changed "+name)
    return len(data)


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--build"]),"Arguments")
    print("Validated",verify(sys.argv[1:]==["--build"]),"tables and paired contrasts.")
