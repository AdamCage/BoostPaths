"""First-round coordinate ascent on frozen joint predicate dictionaries."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from boostpaths import joint
from boostpaths.direction_kernel import njit
from research.joint115 import run as source

OUT = Path("results/126")
METHODS = ("greedy", "root", "coordinate", "joint")


def signature():
    files = ("research/backfit126/run.py", "research/backfit126/plan.md",
             "results/115/runs.jsonl", "results/115/protocol.json")
    return dict(prior=source.signature(), sources={f:source.hash_file(f) for f in files})


def jobs():
    return [(w,s,u) for w,s,u,name in source.jobs() if name=="joint"]


@njit(cache=True)
def objective(x, g, h, minimum, penalty):
    """Keep the original single-precision Gram matrices and operation order."""
    n,m = x.shape
    gram_g = (x*g) @ x.T
    gram_h = (x*h) @ x.T
    gram_n = x @ x.T
    gt, ht = float(g.sum()), float(h.sum())
    singles = np.full(n,-np.inf)
    pairs = np.full((n,n),-np.inf)
    for j in range(n):
        pos = gram_n[j,j]
        if min(pos,m-pos) < minimum:
            continue
        a, b = gram_g[j,j], gram_h[j,j]
        singles[j] = a*a/(b+penalty) + (gt-a)**2/(max(0.,ht-b)+penalty)
    for j in range(n):
        for k in range(j):
            n11 = gram_n[j,k]
            n10, n01 = gram_n[j,j]-n11, gram_n[k,k]-n11
            if min(n11,n10,n01,m-n11-n10-n01) < minimum:
                continue
            a = float(gram_g[j,k])
            b, c = gram_g[j,j]-a, gram_g[k,k]-a
            d = gt-a-b-c
            ha = float(gram_h[j,k])
            hb, hc = gram_h[j,j]-ha, gram_h[k,k]-ha
            hd = ht-ha-hb-hc
            ia = 1./(max(0.,ha)+penalty)
            ib = 1./(max(0.,hb)+penalty)
            ic = 1./(max(0.,hc)+penalty)
            idd = 1./(max(0.,hd)+penalty)
            pairs[j,k] = pairs[k,j] = a*a*ia + b*b*ib + c*c*ic + d*d*idd
    return singles,pairs


def search(singles,pairs,allowed):
    """Return original dictionary indices and counts of accepted/attempted updates."""
    idx = np.flatnonzero(allowed)
    a,b = np.tril_indices(len(idx),-1)
    scores = pairs[idx[a],idx[b]]
    if not len(scores) or not np.isfinite(scores.max()):
        raise ValueError("No eligible pair")
    best = int(scores.argmax())
    full = (int(idx[a[best]]),int(idx[b[best]]))
    ties = int(np.sum(scores==scores[best]))
    i = int(idx[singles[idx].argmax()])
    j = int(idx[pairs[i,idx].argmax()])
    result = {"joint":(full,0,0)}
    if not np.isfinite(pairs[i,j]):
        return {**result, **{m:(None,0,0) for m in METHODS[:-1]}}, ties
    result["greedy"] = ((i,j),0,0)
    count = 0
    while True:
        moving_root = count%2==0
        fixed = j if moving_root else i
        candidate = int(idx[pairs[fixed,idx].argmax()])
        improve = pairs[fixed,candidate] > pairs[i,j]
        if improve:
            if moving_root:
                i = candidate
            else:
                j = candidate
        if count==0:
            result["root"] = ((i,j),int(improve),1)
        if not improve:
            break
        count += 1
    result["coordinate"] = ((i,j),count,count+1)
    return result,ties


def capture(model,x,y):
    """Intercept the exact input and output of the first production screen."""
    code, leaders = joint._code, joint._leaders
    state = {}
    def encode(z,rows,ids,*bank):
        state.update(rows=rows,ids=ids,bank=bank)
        return code(z,rows,ids,*bank)
    def nominate(bits,axis,g,h,minimum,ridge,strategy):
        if strategy!=0 or bits.shape[1]!=384 or "scores" in state:
            raise ValueError("Unexpected screen")
        winners = leaders(bits,axis,g,h,minimum,ridge,strategy)
        state.update(axis=axis,winners=winners,scores=objective(bits,g,h,minimum,ridge))
        return winners
    with patch.object(joint,"_code",encode), patch.object(joint,"_leaders",nominate):
        model.fit(x,y)
    return state


def fit(job):
    width,seed,u = job
    x,y,test,p,cols = source.design(width,seed,u)
    model = source.estimator("joint",seed).set_params(n_estimators=1)
    state = capture(model,x,y)
    ids,bank = state["ids"],state["bank"]
    singles,pairs = state["scores"]
    target = [frozenset(c) for c in (cols[:4],cols[4:])]
    proposals = [list(map(int,t)) for t in model.proposals_]
    ordered = list(map(frozenset,proposals))==target
    nominated = source.covers(model.initial_pair_,cols)
    records = []
    for family,allowed in (("all",np.ones(len(ids),bool)),("multi",~state["axis"])):
        winners,ties = search(singles,pairs,allowed)
        full = winners["joint"][0]
        best = pairs[full]
        if best<=0:
            raise ValueError("Nonpositive optimum")
        mismatch = False
        if family=="multi":
            actual = tuple(map(int,state["winners"][4]))
            mismatch = actual!=full
            if min(actual)<0 or pairs[actual]!=best:
                raise ValueError(("Actual nominee differs in score",job,actual,full))
            winners["joint"] = (actual,0,0)
        greedy = winners["greedy"][0]
        start = 0. if greedy is None else pairs[greedy]
        for method in METHODS:
            pair,updates,attempts = winners[method]
            score = 0. if pair is None else pairs[pair]
            chosen = [] if pair is None else ids[list(pair)].tolist()
            fields = bank[2][chosen]
            cover = source.covers(fields,cols)
            exact = bool(cover and np.all(bank[0][chosen]==5)
                         and set(map(frozenset,fields))==set(target))
            if family=="multi" and method=="joint" and cover!=nominated:
                raise ValueError("Nominee mismatch")
            records.append(dict(family=family,method=method,first=chosen[0] if chosen else -1,
                      second=chosen[1] if chosen else -1,available=bool(chosen),cover=cover,
                      exact=exact,score=float(score),relative=float(score/best),
                      gain=float((score-start)/best),updates=updates,attempts=attempts,
                      ties=ties,tie_override=mismatch))
    return dict(width=width,seed=seed,u=u,data_hash=source.digest(x,y,test,p,cols),
                screen_hash=source.digest(state["rows"],ids,*bank),size=len(ids),
                offered=source.covers(model.initial_supports_,cols),nominated=nominated,
                proposals=proposals,guided_exact=ordered,records=records)


def tables(rows):
    archived = { (r["width"],r["seed"],r["u"]):r
                 for r in map(json.loads,(source.OUT/"runs.jsonl").read_bytes().splitlines())
                 if r["model"]=="joint" }
    if [(r["width"],r["seed"],r["u"]) for r in rows]!=jobs() or len(rows)!=144:
        raise ValueError("Missing designs")
    flat = []
    for r in rows:
        ref = archived[r["width"],r["seed"],r["u"]]
        if any(ref[k]!=r[k] for k in ("data_hash","offered","nominated")):
            raise ValueError("Changed design or nomination")
        shared = {k:v for k,v in r.items() if k not in ("records","proposals")}
        if [(e["family"],e["method"]) for e in r["records"]]!=[
                (f,m) for f in ("all","multi") for m in METHODS]:
            raise ValueError("Missing method")
        for rec in r["records"]:
            if not (0<=rec["relative"]<=1 and rec["gain"]>=0 and rec["exact"]<=rec["cover"]<=r["offered"]):
                raise ValueError("Inconsistent winner")
            flat.append({**shared,**rec})
    frame = pd.DataFrame(flat)
    means = frame.groupby(["width","u","family","method"],sort=False).agg(
        runs=("seed","size"),guided_exact=("guided_exact","sum"),offered=("offered","sum"),
        available=("available","sum"),cover=("cover","sum"),exact=("exact","sum"),
        relative=("relative","mean"),gain=("gain","mean"),updates=("updates","mean"),
        max_updates=("updates","max"),attempts=("attempts","mean"),overrides=("tie_override","sum"))
    return dict(fits=frame,means=means.reset_index())


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
