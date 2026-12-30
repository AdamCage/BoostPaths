"""Design-conditional bound for the joint Newton nomination on experiment 115."""
import json
from math import exp, log, sqrt
from pathlib import Path

from research.joint115 import run as source
from boostpaths.joint import _bank, _code, _leaders
from boostpaths.contrast_kernel import bin_columns
from boostpaths.direction_kernel import njit
import numpy as np
import pandas as pd
from scipy.stats import binom
from threadpoolctl import threadpool_limits

OUT = Path("results/120")
SIZES = (64,128,256,384,512,1024)


def signature():
    files = ("research/certify120/plan.md","research/certify120/run.py",
             "results/115/runs.jsonl","results/115/protocol.json",
             "research/certify120/amendment.md","research/certify120/initial.py",
             "results/120/initial/protocol.json","results/120/initial/runs.jsonl")
    return dict(sizes=list(SIZES),prior=source.signature(),sources={p:source.hash_file(p) for p in files})


@njit(cache=True)
def stats(bits, signs, valid, minimum):
    """Count allowed pairs and find max squared signal projection for false pairs."""
    n = len(signs)
    counts, signed = bits @ bits.T, (bits*signs) @ bits.T
    total = int(signs.sum())
    true = false = 0
    peak = 0.
    for i in range(len(bits)):
        for j in range(i):
            a = counts[i,j]
            b,c = counts[i,i]-a,counts[j,j]-a
            d = n-a-b-c
            if min(a,b,c,d)<minimum:
                continue
            if valid[i]>=0 and valid[j]>=0 and (valid[i]|valid[j])==255:
                true += 1
            else:
                u = signed[i,j]
                v,w = signed[i,i]-u,signed[j,j]-u
                # All counts and signed counts are exact integers here.
                q = (int(u)**2/int(a)+int(v)**2/int(b)+int(w)**2/int(c)
                     +(total-int(u)-int(v)-int(w))**2/int(d))
                peak = max(peak,q)
                false += 1
    return true,false,peak


def upper_tail(cutoff,mass,rank=4):
    """Noncentral quadratic upper bound for independent centered Bernoulli noise."""
    variance = .25
    if cutoff<=0 or cutoff**2 <= rank*variance+mass:
        return 1.
    v = rank*variance
    w = (v+sqrt(v*v+4*mass*cutoff**2))/(2*cutoff**2)
    t = (1-w)/(2*variance)
    return min(1.,exp(-t*cutoff**2-rank/2*log(w)+t*mass/w))


def certificate(s,all_signs,penalty,correct,other,peak):
    n,m = len(all_signs),len(s)
    intercept = .4*abs(all_signs.mean()) + sqrt(log(200)/(2*n))
    h = max(1e-6,.25-intercept**2)
    k = int(binom.ppf(.01,m,.9))
    miss = float(binom.cdf(k-1,m,.9))
    lower = max(0.,k-.5*m-intercept*abs(s.sum()))/sqrt(m+4*penalty/h)
    cutoff = lower-intercept*sqrt(m)
    chance = min(1.,other*upper_tail(cutoff,.16*peak))
    bound = max(0.,1.-.01-miss-chance) if correct else 0.
    return dict(bound=float(bound),quantile=k,miss=miss,intercept=float(intercept),
                lower=lower,cutoff=cutoff,wrong=chance)


def first_design(x,seed,size):
    """Reconstruct the first draw including capacity unused by the axes."""
    rng,draw,_ = map(np.random.default_rng,np.random.SeedSequence(seed).spawn(3))
    rows = rng.choice(len(x),len(x),replace=False)[:size]
    _,cuts = bin_columns(x,16)
    bank,axes,_ = _bank(cuts,np.arange(12),draw,False,[])
    model = source.estimator("joint",seed)
    if axes!=12 or model.width!=96:
        raise ValueError("Unexpected dictionary")
    singles = draw.choice(axes,axes,replace=False)
    ids = np.unique(np.concatenate((singles,axes+draw.choice(len(bank[0])-axes,model.width-axes,replace=False),
                                    np.flatnonzero(bank[0]==5))))
    return rows,ids,bank,axes,_code(x,rows,ids,*bank)


def fit(job):
    seed,size = job
    x,y,_,_,cols = source.design(12,seed,0.)
    signs = x[:,cols].prod(axis=1)
    split = int(.7*len(y))
    rows,ids,bank,axes,bits = first_design(x,seed,size)
    masks = []
    tags = {c:1<<i for i,c in enumerate(cols)}
    for j in ids:
        fields = bank[2][j]
        masks.append(sum(tags[c] for c in fields) if all(c in tags for c in fields) else -1)
    masks = np.array(masks)
    minimum = max(1,int(np.ceil(4*size/split)))
    ridge = 3.*size/split
    s = signs[rows].astype("f")
    p0 = (y.sum()+.5)/(len(y)+1.)
    with threadpool_limits(limits=1,user_api="blas"):
        multi = ids>=axes
        good,bad,worst = stats(bits[multi],s,masks[multi],minimum)
        pair = _leaders(bits,ids<axes,(y[rows]-p0).astype("f"),
                        np.full(size,p0*(1.-p0),dtype="f"),minimum,ridge,0)[4]
    nominated = source.covers(bank[2][ids[pair]],cols) if pair[0]>=0 else False
    return dict(seed=seed,size=size,correct=good,other=bad,peak=worst,
                nominated=nominated,**certificate(s,signs,ridge,good,bad,worst))


def jobs():
    return [(s,m) for s in source.SEEDS for m in SIZES]


def tables(rows):
    if [(r["seed"],r["size"]) for r in rows]!=jobs():
        raise ValueError("Missing designs")
    old = {r["seed"]:r["nominated"] for r in map(json.loads,(source.OUT/"runs.jsonl").read_bytes().splitlines())
           if r["width"]==12 and r["model"]=="joint" and r["u"]==0.}
    for r in rows:
        if (not 0<=r["bound"]<=1 or not 0<=r["peak"]<=r["size"]+1e-8
                or r["size"]==384 and old[r["seed"]]!=r["nominated"]):
            raise ValueError("Invalid bound or different nominee")
    data = pd.DataFrame(rows)
    means = data.assign(positive=data.bound>0.,strong=data.bound>=.95).groupby("size").agg(
        designs=("seed","size"),nominated=("nominated","sum"),min_bound=("bound","min"),
        mean_bound=("bound","mean"),max_bound=("bound","max"),nonempty=("positive","sum"),
        at95=("strong","sum"),max_mass=("peak","max"),max_false=("other","max"))
    return dict(fits=data,means=means.reset_index())


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
