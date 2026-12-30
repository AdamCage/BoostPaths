"""Supplementary exact check of the signed display for every fitted model.

This post-registration audit cannot select or alter an estimator. It refits
the locked winners independently, discards all individual weights, and
links each aggregate to the original contribution tensor by SHA-256.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from research.horizon244 import run, search, panel
from research.horizon244.search import old, source
from boostpaths.horizon_paths.ranking import signed_radius, verify_ranking

OUT = search.OUT/"certificates.jsonl"


def assess(values,b,fixed):
    """Compare exact dyadics to the geometric scan, including unreachable cases."""
    exact_base = b if fixed else np.zeros_like(b)
    scan = panel.ReferencePanel(b,4,fixed=fixed)
    thresholds = tuple(Fraction(t+1.e-12) for t in panel.RADII)
    h = sha256()
    solved = zero = infinite = different = status = 0
    worst = 0.
    total = Fraction(0)
    counts = [0]*len(thresholds)
    for matrix in values.transpose(1,0,2):
        proof = signed_radius(matrix,exact_base,4,k=3,slack=panel.SLACK)
        verify_ranking(proof,matrix,exact_base,4,k=3,slack=panel.SLACK)
        r = proof.radius
        # The digest binds the result to the complete set of rational witnesses.
        h.update((repr(proof)+"\n").encode("ascii"))
        solved += len(proof.bounds)
        zero += r==0
        infinite += r is None
        total += 1 if r is None else r
        hit = scan.boundary(matrix,k=3,slack=panel.SLACK)
        distance = hit.distance
        if (r is None)!=math.isinf(distance):
            status += 1
        elif r is not None:
            worst = max(worst,abs(float(r)-distance))
        for i,t in enumerate(thresholds):
            ok = r is None or r>t
            counts[i] += ok
            different += ok!=(distance>float(t))
    return dict(sha=h.hexdigest(),solved=solved,contrasts=len(values[0])*6*(values.shape[2]-3),
                zero=zero,infinite=infinite,capped=float(total),stable=counts,
                finite_error=worst,status=int(status),disagreements=int(different))


def job(key,params,meta):
    task,seed,name = key
    old.warm()
    pack,observed = search.inputs(task,seed)
    if observed!=meta:
        raise ValueError("Different input")
    x,_,test,_,_,_,groups = pack
    model,native,_ = run.refit(name,x,pack[1],params)
    d = old.match.design(task,x,test,groups)
    sample = test[:32]
    refs = x[np.r_[d.background,d.reserve]]
    fun = (panel.trees.prepare(name,native) if name in old.LIBS else
           lambda sample,ref:model.explain(sample,reference=ref,groups=groups))
    parts = [fun(sample,ref) for ref in refs]
    b = np.array([a for a,_ in parts])
    values = np.stack([v for _,v in parts])
    changes = old.match.a.deletion(model.decision_function,model.decision_function(sample),
                                   sample,x,d,values[:4].mean(axis=0))
    return dict(task=task,seed=seed,model=name,game_hash=source.digest(b,values,changes),
                moving=assess(values,b,False),fixed=assess(values,b,True))


def stamp():
    paths = (run.STAMP,Path(__file__),Path("src/boostpaths/horizon_paths/ranking.py"))
    return sha256(b"".join(source.hash_file(p).encode() for p in paths)).hexdigest()


def calculate(workers,replay):
    params = run.fits(search.inner(search.verify_stamp()))
    if run.STAMP.read_bytes()!=source.encode(run.signature()):
        raise ValueError("Refit registration")
    previous = search.load_rows(search.PREVIOUS)
    digest = stamp()
    cache = Path("outputs/horizon244")/digest
    cache.mkdir(parents=True,exist_ok=True)
    records = {}
    def priority(k):
        return k[0]!="year",k[2]!="catboost",-params[k][0]["rounds"][0],k
    with ProcessPoolExecutor(workers) as pool:
        running = {}
        for k in sorted(params,key=priority):
            path = cache/("ranking-%s-%d-%s.json"%k)
            if path.exists() and not replay:
                records[k] = json.loads(path.read_bytes())
            else:
                running[pool.submit(job,k,params[k][0],previous[k]["meta"])] = k,path
        for f in as_completed(running):
            k,path = running[f]
            r = records[k] = f.result()
            if not replay:
                tmp = path.with_suffix(".partial")
                tmp.write_bytes(source.encode(r))
                tmp.replace(path)
            print(len(records),*k,"checked",r["fixed"]["solved"],"disagreements",
                  r["fixed"]["disagreements"]+r["moving"]["disagreements"],flush=True)
    if (digest!=stamp() or source.encode(run.signature())!=run.STAMP.read_bytes()
            or not run.EXACT.is_file()):
        raise ValueError("Require completed refits and unmodified audit")
    games = search.load_rows(run.EXACT)
    for k,r in records.items():
        if (r["task"],r["seed"],r["model"])!=k or r["game_hash"]!=games[k]["game_hash"]:
            raise ValueError(("Changed single-reference values",k))
    data = b"".join(source.encode(records[k]) for k in old.keys())
    if not replay:
        with OUT.open("xb") as f:
            f.write(data)
    if OUT.read_bytes()!=data:
        raise ValueError("Different rational audit")
    print("Verified",len(records),"models, including all signed pair comparisons.")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build",action="store_true")
    mode.add_argument("--replay",action="store_true")
    cli.add_argument("--workers",type=int,default=7)
    args = cli.parse_args()
    calculate(args.workers,args.replay)
