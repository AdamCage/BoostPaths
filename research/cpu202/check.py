"""Audit CPU ledgers, reconstruct fitted pairs and recompute the primary decision in stdlib."""
from itertools import product
from math import comb,isfinite
from pathlib import Path
from statistics import mean,median
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.confirm143.check_scale import _protocol
from research.confirm143.check_bench import LIBS,_rank,_csv
from research.joint115.verify import archive,require,close
from research.ratio188.verify import validate
from research.suite169.check import _pair
from research.subtree177.verify import contrast,pooled

SEEDS = (203011,203014)
MODELS = ("aligned",*LIBS)
PHASES = ("fixed","tuned")
FIELDS = ("logloss","brier","auc","fraction90","top3","mask_win","cpu","paths","predict","explain")


def ledger(r,name,cap,meta):
    """Walk every affordable prefix. Refits that leave the best six cease to count."""
    t,s = r["task"],r["seed"]
    entry = r["search"][name]
    trials = entry["trials"]
    blocks = entry["blocks"]
    cols = [i for b in blocks for i in b]
    require(len(cols)==len(set(cols)) and set(cols)<=set(range(meta["features"]))
            and all(len(b)>=2 for b in blocks),"bad logical field")
    tm = r["cpu"]
    z = tm["ledger"][name]
    target = tm["target_ns"]
    floor = 6+bool(blocks)
    require(floor<=len(trials)<=512 and len(z["clock"])==len(trials) and target>0,(t,s,name,"trials"))
    live,total,real = [],0,0
    for i,(trial,u) in enumerate(zip(trials,z["clock"],strict=True)):
        if i<6 or i==6 and blocks:
            require(trial["native"]==(i==6),("indicators",name))
        require((blocks or not trial["native"]) and 1<=trial["rounds"]<=trial["evaluated"]<=cap and
                0<=trial["loss"]<float("inf") and len(trial["curve"])==64 and
                all(type(u[k]) is int and u[k]>=0 for k in ("refit_ns","search_ns")),"invalid candidate")
        p = trial["params"]
        require(p[dict(catboost="thread_count",lightgbm="num_threads",xgboost="nthread")[name]]==1,
                (name,"threads"))
        if name=="catboost":
            require(p["leaf_estimation_iterations"]==10,"CatBoost settings")
        live.append(i)
        live.sort(key=lambda j:(trials[j]["loss"],j))
        live = live[:6]
        require(i in live or u["refit_ns"]==0,(t,s,name,"unchosen fit"))
        real += sum(u.values())
        total += u["search_ns"]
        credit = total+sum(z["clock"][j]["refit_ns"] for j in live)
        if i==5:
            require(credit<=z["fixed_ns"],"fixed CPU")
        if i+1>=floor and i+1<len(trials):
            require(credit<target,(t,s,name,"continued after budget"))
    require(credit==z["cost_ns"] and (credit>=target or len(trials)==512) and
            z["full_ns"]>=real>=credit and z["full_ns"]>=z["fixed_ns"],(t,s,name,"total CPU"))
    for phase,ix in (("fixed",list(range(6))),("tuned",sorted(live))):
        k = phase+"_"+name
        v = r["records"][k]
        require(v["indices"]==ix and v["rounds"]==[trials[j]["rounds"] for j in ix] and
                v["evaluated"]==[trials[j]["evaluated"] for j in ix] and
                v["path_losses"]==[trials[j]["loss"] for j in ix],(t,s,k,"final subset"))
        close(tm["rows"][k]["cpu"],z["fixed_ns" if phase=="fixed" else "full_ns"]/1.e9)
    return dict(task=t,seed=s,model=name,trials=len(trials),native_fields=len(blocks),
                native_trials=sum(v["native"] for v in trials),
                native_selected=sum(trials[j]["native"] for j in live),novel=sum(j>=6 for j in live),
                budget=target/1.e9,counted=credit/1.e9,ratio=credit/target,met=credit>=target,
                actual=z["full_ns"]/1.e9,fixed=z["fixed_ns"]/1.e9)


def audit(tag):
    lock = _protocol(201)
    cfg = _protocol(tag)
    panels = cfg["panels"]
    tasks = cfg["order"]
    require(tag in (202,203) and lock["candidate"]==dict(alignment="refine",n_estimators=768,random_state=0)
            and tuple(lock["seeds"])==tuple(cfg["seeds"])==SEEDS and cfg["cap"]==(64 if tag==202 else 768)
            and tuple(lock["libraries"])==LIBS and lock["alpha"]==.05 and lock["threshold"]==.03,
            "201 decision")
    require(sorted(panels["all"])==sorted(tasks) and len(set(tasks))==len(tasks),"task registry")
    if tag==203:
        require(sorted(t for p in lock["order"] for t in panels[p])==sorted(tasks),"203 groups")
        for t in tasks:
            m = cfg["data"][t]
            require(700<=m["n_train"]+m["n_test"]<=20000 and 5<=m["groups"]<=48 and
                    m["features"]<=96 and m["n_test"]>=32, (t,"size limits"))
    raw = {}
    detail = []
    for r in archive(tag,len(tasks)*2):
        t,s = r["task"],r["seed"]
        ident = (t,s)
        require(ident not in raw and r["prefix_checked"]==(tag==202) and len(r["records"])==7 and
                set(r["search"])==set(LIBS),(ident,"ledger"))
        meta = {**cfg["data"][t],**cfg["train"][t][str(s)]}
        close(r["cpu"]["rows"]["aligned"]["cpu"],r["cpu"]["target_ns"]/1.e9)
        for lib in LIBS:
            detail.append(ledger(r,lib,cfg["cap"],meta))
        for k,v in r["records"].items():
            m = v["model"]
            validate(v,(t,s,m))
            require(k=="aligned" and m==k or m in LIBS and k in ("fixed_"+m,"tuned_"+m),k)
            require(all(v[j]==a for j,a in meta.items()) and max(v["evaluated"])<=cfg["cap"],
                    (t,s,k,"changed data"))
            if m=="aligned":
                require(len(v["aligned"])==6 and all(0<=a<=((v["rounds"][i]+3)//4 if i in (1,5) else 0)
                        for i,a in enumerate(v["aligned"])),(t,s,"candidate maps"))
        require(len({str(r["search"][lib]["blocks"]) for lib in LIBS})==1,(t,s,"coding"))
        raw[ident] = r
    _csv(tag,"budget","task seed model",detail)
    points,means,effects = [],[],[]
    for phase in PHASES:
        values = {}
        for t,m in product(tasks,MODELS):
            key = m if m=="aligned" else phase+"_"+m
            pair = [dict(**raw[t,s]["records"][key],**raw[t,s]["cpu"]["rows"][key]) for s in SEEDS]
            p = _pair(*pair)
            values[t,m] = dict(task=t,model=m,**{k:p[k] for k in FIELDS})
        _rank(values,tasks,MODELS)
        points.extend(dict(**p,phase=phase) for p in values.values())
        for name,group in panels.items():
            means.extend(pooled([values[t,m] for t in group],model=m,panel=name,phase=phase) for m in MODELS)
            effects.extend(dict(**v,phase=phase) for v in
                           contrast(values,group,[("aligned",m) for m in LIBS],name))
    _csv(tag,"tasks","phase task model",points)
    _csv(tag,"means","phase panel model",means)
    _csv(tag,"effects","phase panel metric model rival",effects)
    tests = [v for v in effects if v["phase"]=="tuned" and v["panel"]=="all"]
    passed = sum(v["passed"] for v in tests if v["metric"]=="logloss")
    explained = sum(v["passed"] for v in tests if v["metric"]!="logloss")
    funded = sum(v["met"] for v in detail)
    require(len(tests)==12,"decision family")
    role = "pilot" if tag==202 else "prospective"
    print(f"{tag} {role}, {len(tasks)} tasks, {sum(v['trials'] for v in detail)} library trials, "
          f"{funded}/{len(detail)} budgets. Prediction {passed}/3, explanation {explained}/9, "
          f"joint={tag==203 and passed==3 and explained==9 and funded==len(detail)}.")
    return cfg,points,detail


if __name__=="__main__":
    audit(202)
    if (ROOT/"results/203/runs.jsonl").exists():
        audit(203)
