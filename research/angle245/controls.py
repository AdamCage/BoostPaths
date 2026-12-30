"""Frozen leaf-penalty controls. No test predictions at this stage."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path

from research.horizon244 import run as prior
from research.horizon244 import search
from research.horizon244.search import old, source, CAP

OUT = Path("results/245")
REGISTER = OUT/"protocol.json"
CURVES = OUT/"controls.jsonl"
GRID = dict(A=(6,.12,2.),B=(8,.09,2.),C=(8,.09,6.),D=(8,.05,2.),E=(8,.05,6.))
LEAF = ("axis","canopy","free")
BRANCH = ("jump","flat","open","angle","residual")
SLOTS = "ABE"


def settings(name,slot):
    d,r,l = GRID[slot]
    return dict(n_estimators=CAP,max_depth=d,learning_rate=r,l2=l,mode=name,
                min_leaf=16,max_bins=128,patience=50)


def signature():
    if prior.STAMP.read_bytes()!=source.encode(prior.signature()):
        raise ValueError("Changed prior")
    files = ("research/angle245/plan.md","research/angle245/controls.py",
             "research/horizon244/search.py","results/244/manifest.json",
             "results/244/runs.jsonl","results/244/exact.jsonl","results/244/refit.json",
             "results/244/protocol.json","results/244/decisions.json")
    return dict(files={k:source.hash_file(k) for k in files},grid=GRID,cap=CAP,
                primary="angle",leaf=LEAF,branch=BRANCH,slots=SLOTS,cases=old.CASES)


def by_key(path):
    d = {}
    for line in path.read_bytes().splitlines():
        r = json.loads(line)
        k = tuple(r["key"])
        if k in d:
            raise ValueError("Repeated key")
        d[k] = r
    return d


def stamp(path,doc,create=False):
    data = source.encode(doc)
    if create:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as f:
            f.write(data)
    if path.read_bytes()!=data:
        raise ValueError(("Changed protocol",path))
    return sha256(data).hexdigest()


def keys():
    return [(t,s,m,c) for t,s in old.CASES for m in LEAF
            for c in ("CDE" if m!="free" else "E")]


def validate(k,r):
    expected = settings(*k[2:])
    if set(r)!={"key","ns","trial"} or tuple(r["key"])!=k:
        raise ValueError(("Key",k))
    base = dict(params=expected,curve=r["trial"]["curve"][:384])
    search.check(r,k,base)


def job(k):
    t,s,m,c = k
    meta = search.load_rows(search.JOURNAL)[t,s,m]["meta"]
    return search.job(k,settings(m,c),meta)


def compute(args,register,signature,jobs,path,fit,check):
    token = stamp(register,signature(),args.freeze)
    if args.freeze:
        print("Registered",len(jobs),token)
        return
    if args.build and path.exists():
        raise FileExistsError("Use --replay")
    archive = {} if args.build else by_key(path)
    if not args.build:
        if list(archive)!=jobs:
            raise ValueError("Archive order")
        for k,r in archive.items():
            check(k,r)
        if not args.replay:
            print("Verified",len(archive),path)
            return
    cache = Path("outputs/angle245")/token
    cache.mkdir(parents=True,exist_ok=True)
    records = {}
    def priority(k):
        return k[0]!="year", k[-1] not in ("D","E"), k[0]!="sgemm", k
    with ProcessPoolExecutor(args.workers) as pool:
        running = {}
        for k in sorted(jobs,key=priority):
            f = cache/("-".join(map(str,k))+".json")
            if args.build and f.exists():
                records[k] = json.loads(f.read_bytes())
                check(k,records[k])
            else:
                running[pool.submit(fit,k)] = k,f
        for future in as_completed(running):
            k,f = running[future]
            r = json.loads(source.encode(future.result()))
            check(k,r)
            if args.replay:
                if {a:b for a,b in r.items() if a!="ns"}!={
                        a:b for a,b in archive[k].items() if a!="ns"}:
                    raise ValueError(("Changed result",k))
            else:
                tmp = f.with_suffix(".partial")
                tmp.write_bytes(source.encode(r))
                tmp.replace(f)
            records[k] = r
            print(len(records),*k,"CPU",round(r["ns"]/1.e9,2),flush=True)
    if token!=stamp(register,signature()):
        raise ValueError("Changed registration")
    if args.build:
        with path.open("xb") as f:
            f.write(b"".join(source.encode(records[k]) for k in jobs))
    print("Replicated" if args.replay else "Stored",len(records),path)


def arguments():
    cli = argparse.ArgumentParser()
    mode = cli.add_mutually_exclusive_group()
    for flag in ("freeze","build","replay"):
        mode.add_argument("--"+flag,action="store_true")
    cli.add_argument("--workers",type=int,default=10)
    return cli.parse_args()


if __name__=="__main__":
    compute(arguments(),REGISTER,signature,keys(),CURVES,job,validate)
