"""244. Extend the *same* validation runs. No new test scores at this stage."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
from pathlib import Path
from time import process_time_ns

from research.canopy243 import run as old

OUT = Path("results/244")
PLAN = OUT/"protocol.json"
PICKS = OUT/"decisions.json"
JOURNAL = OUT/"runs.jsonl"
PREVIOUS = old.OUT/"runs.jsonl"
PRIOR_HASH = "9cf140208ce9d870bb9e7416c71ded2cf82aed2a6cf467ab1025760ab1a090a3"
CAP = 1536
source = old.source


def signature():
    prior = old.signature()
    if (json.loads((old.OUT/"protocol.json").read_bytes())!=prior or
            source.hash_file(PREVIOUS)!=PRIOR_HASH):
        raise ValueError("Changed prior experiment")
    files = ("research/horizon244/search.py","research/horizon244/plan.md",
             "results/243/manifest.json","results/243/protocol.json",PREVIOUS.as_posix())
    return dict(prior,cap=CAP,prior_cap=old.CAP,patience=50,trial_count=293,
                files={**prior["files"],**{p:source.hash_file(p) for p in files}})


def verify_stamp():
    stamp = signature()
    if PLAN.read_bytes()!=source.encode(stamp):
        raise ValueError("Search protocol changed")
    return source.hash_file(PLAN)


def load_rows(path):
    rows = dict(zip(old.keys(),map(json.loads,path.read_bytes().splitlines()),strict=True))
    for k,row in rows.items():
        if k!=(row["task"],row["seed"],row["model"]):
            raise ValueError("Job order")
    return rows


@lru_cache(maxsize=1)
def inputs(t,s):
    return old.panel.load(t,s-old.START) if t=="jannis" else old.data.load(t,s)


def extend(model,p):
    return dict(p,n_estimators=CAP) if model in old.MODES else dict(p)


def validate(model,params,x,y,tr,va):
    """Measure just the materialization and fit of one inner training split."""
    start = process_time_ns()
    a,b,valid = x[tr],y[tr],(x[va],y[va])
    if model in old.MODES:
        fitted = old.CanopyBoost(**params).fit(a,b,eval_set=valid)
        curve = fitted.validation_curve_
    else:
        fitted,curve = old.race.search.train(model,params,a,b,CAP,valid,[])
    ns = process_time_ns()-start
    trial = old.race._trial(params,curve,CAP)
    if model in old.MODES and trial["rounds"]!=fitted.n_estimators_:
        raise ValueError("Curve and saved model disagree")
    return trial,ns


def job(key,params,meta):
    t,s,m,_ = key
    old.warm()
    (x,y,_,_,tr,va,_),actual = inputs(t,s)
    if actual!=meta:
        raise ValueError(("Changed split",key))
    trial,ns = validate(m,params,x,y,tr,va)
    return dict(key=list(key),trial=trial,ns=ns)


def check(record,key,base):
    got,ns = record["trial"],record["ns"]
    expected = extend(key[2],base["params"])
    if (set(record)!={"key","trial","ns"} or record["key"]!=list(key) or
            type(ns) is not int or ns<0 or got!=old.race._trial(expected,got["curve"],CAP)):
        raise ValueError(("Trial",key))
    if got["curve"][:old.CAP]!=base["curve"]:
        raise ValueError(("Not an exact extension",key))
    best = 0
    for step,loss in enumerate(got["curve"]):
        if loss<got["curve"][best]:
            best = step
        if step-best>=50 and step+1!=got["evaluated"]:
            raise ValueError(("Training past patience",key))
    if got["evaluated"]!=min(CAP,best+51):
        raise ValueError(("Stopped prematurely",key))


def jobs(prior):
    return {(*k,i):trial for k,r in prior.items()
            for i,trial in enumerate(r["details"]["trials"])}


def cached(stamp,key):
    return Path("outputs/horizon244")/stamp/("inner-%s-%d-%s-%02d.json"%key)


def inner(stamp):
    """Read the sealed journal where available, otherwise the local checkpoints."""
    previous = jobs(load_rows(PREVIOUS))
    if JOURNAL.exists():
        current = load_rows(JOURNAL)
        records = {(*k,i):dict(key=[*k,i],trial=trial,ns=ns)
                   for k,r in current.items()
                   for i,(trial,ns) in enumerate(zip(r["details"]["trials"],r["cpu"]["search_ns"],strict=True))}
    else:
        records = {k:json.loads(cached(stamp,k).read_bytes()) for k in previous}
    if records.keys()!=previous.keys() or len(records)!=293:
        raise ValueError("Incomplete trial panel")
    for k,r in records.items():
        check(r,k,previous[k])
    return records


def choose(records):
    """Lexicographic (loss, trial slot, round). Only validation data enter the choice."""
    result = []
    for key in old.keys():
        trials = [r["trial"] for k,r in sorted(records.items()) if k[:3]==key]
        winner = min(range(len(trials)),key=lambda i:trials[i]["loss"])
        result.append(dict(key=list(key),winner=winner,rounds=trials[winner]["rounds"],
                           curves=[t["curve_hash"] for t in trials]))
    return source.encode(result)


def order(key,trial):
    # Expensive numeric trials first. Use only old validation lengths and widths.
    t,s,m,i = key
    p = trial["params"]
    depth = p.get("depth",p.get("max_depth",0))
    return (t!="year",trial["evaluated"]<old.CAP,m not in old.MODES,-depth,
            t!="sgemm",i,s,m)


def calculate(stamp,replay,workers):
    prior = load_rows(PREVIOUS)
    all_jobs = jobs(prior)
    if len(all_jobs)!=293:
        raise ValueError("Settings changed")
    saved = inner(stamp) if replay else {}
    if replay and choose(saved)!=PICKS.read_bytes():
        raise ValueError("Changed selections")
    old.warm()
    finished = 0
    with ProcessPoolExecutor(workers) as pool:
        running = {}
        for k in sorted(all_jobs,key=lambda k:order(k,all_jobs[k])):
            path = cached(stamp,k)
            if not replay and path.is_file():
                check(json.loads(path.read_bytes()),k,all_jobs[k])
                finished += 1
                continue
            args = k,extend(k[2],all_jobs[k]["params"]),prior[k[:3]]["meta"]
            running[pool.submit(job,*args)] = k
        for future in as_completed(running):
            k = running[future]
            row = future.result()
            check(row,k,all_jobs[k])
            if replay:
                if row["trial"]!=saved[k]["trial"]:
                    raise ValueError(("Different validation result",k))
            else:
                path = cached(stamp,k)
                path.parent.mkdir(parents=True,exist_ok=True)
                tmp = path.with_suffix(".partial")
                tmp.write_bytes(source.encode(row))
                tmp.replace(path)
            finished += 1
            print(finished,*k,"CPU",round(row["ns"]/1.e9,2),flush=True)
    if verify_stamp()!=stamp:
        raise ValueError("Changed sources")
    records = inner(stamp)
    if not replay:
        with PICKS.open("xb") as f:
            f.write(choose(records))
    if choose(records)!=PICKS.read_bytes():
        raise ValueError("Selection mismatch")
    print("Replicated" if replay else "Extended",len(records),"curves and",len(prior),"selections.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("freeze","build","replay"):
        mode.add_argument("--"+flag,action="store_true")
    parser.add_argument("--workers",type=int,default=10)
    args = parser.parse_args()
    if args.freeze:
        OUT.mkdir(exist_ok=True,parents=True)
        with PLAN.open("xb") as f:
            f.write(source.encode(signature()))
        return
    stamp = verify_stamp()
    if args.build and (PICKS.exists() or JOURNAL.exists()):
        raise FileExistsError("Use --replay")
    if args.build or args.replay:
        calculate(stamp,args.replay,args.workers)
    elif choose(inner(stamp))!=PICKS.read_bytes():
        raise ValueError("Selection mismatch")
    else:
        print("Verified 293 curves, including every 384-round prefix, and 112 selections.")


if __name__=="__main__":
    main()
