"""Reconstruct choices from frozen validation paths using the standard library."""
from hashlib import sha256
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

from research.angle245.check_search import (CASES, NEW, OUT, ROOT, LEAF, BRANCH, LIBS,
                                            check_search, _require as require)
from research.horizon244 import check as prev

TASKS = ("year","sgemm","cook")
PANELS = CASES+NEW
OWN = LEAF+BRANCH
MODELS = OWN+LIBS
LOCK = OUT/"refit.json"
FITS = OUT/"fits.jsonl"


def encode(doc):
    return (json.dumps(doc,ensure_ascii=False,sort_keys=True,
                       allow_nan=False)+"\n").encode()


def digest(name):
    data = (ROOT/name).read_bytes()
    if name.endswith((".md",".py")):
        data = data.replace(b"\r\n",b"\n")
    return sha256(data).hexdigest()


def previous():
    old,exact = {},{}
    for r in prev.check_runs():
        k = r["task"],r["seed"],r["model"]
        old[k] = r
    for line in (ROOT/"results/244/exact.jsonl").read_bytes().splitlines():
        r = json.loads(line)
        key = r["task"],r["seed"],r["model"]
        require(key not in exact,"Repeated previous game")
        exact[key] = r
    require(old.keys()==exact.keys(),"Previous games")
    return old,exact


def merge(old,new):
    pool,available = {},{}
    for k,r in old.items():
        name = k[2]
        if name not in MODELS:
            continue
        d = r["details"]
        for i,(trial,ns) in enumerate(zip(d["trials"],r["cpu"]["search_ns"],strict=True)):
            slot = str(i) if name in LIBS else "AB"[i]
            key = (*k,slot)
            pool[key] = dict(key=list(key),trial=trial,ns=ns)
            if d["indices"]==[i]:
                available[key] = r
    require(len(pool)==261 and len(available)==96 and not pool.keys()&new.keys(),
            "Ambiguous or missing archived trials")
    pool.update(new)
    require(len(pool)==655,"Incomplete pool")
    return pool,available


def choices(pool):
    picks = {}
    for t,s in PANELS:
        for m in MODELS:
            if m in LIBS:
                slots = [str(i) for i in range(sum(k[:3]==(t,s,m) for k in pool))]
            else:
                slots = list("E" if m=="residual" else "ABE")
            rows = [pool[t,s,m,a] for a in slots]
            i = min(range(len(rows)),key=lambda i:rows[i]["trial"]["loss"])
            r = rows[i]["trial"]
            picks[t,s,m] = dict(key=[t,s,m,slots[i]],rounds=r["rounds"],slots=slots,
                                curves=[q["trial"]["curve_hash"] for q in rows],
                                search_ns=sum(q["ns"] for q in rows))
    return picks


def required(picks):
    jobs = {tuple(p["key"]) for p in picks.values()}
    jobs.update((t,s,m,"E") for t,s in CASES if t in TASKS for m in OWN)
    jobs.update((t,s,m,k) for t,s in CASES if t=="year"
                for m in ("axis","canopy") for k in "BCDE")
    return sorted(jobs)


def make_lock(pool,available,picks):
    files = ("research/angle245/check_search.py","research/angle245/decisions.py",
             "research/angle245/run.py","research/angle245/audit.py",
             "research/angle245/paired.py","research/angle245/paired.md",
             "research/horizon244/check.py","research/horizon244/tables.py",
             "research/canopy243/check.py",
             *(f"results/245/{k}.jsonl" for k in ("controls","branches","fresh")),
             "results/245/transfer.json")
    jobs = required(picks)
    return dict(files={f:digest(f) for f in files},decisions=list(picks.values()),
                refits=[dict(key=list(k),origin=244 if k in available else 245,
                             rounds=pool[k]["trial"]["rounds"],
                             curve=pool[k]["trial"]["curve_hash"]) for k in jobs])


def prepare():
    old,exact = previous()
    pool,available = merge(old,check_search())
    picks = choices(pool)
    return old,exact,pool,available,picks


def verify(doc):
    require(LOCK.read_bytes()==encode(doc),"Refit registration differs")


if __name__=="__main__":
    _,_,pool,available,picks = prepare()
    verify(make_lock(pool,available,picks))
    print(len(pool),"trials,",len(picks),"selections,",len(required(picks)),"unique fits")
