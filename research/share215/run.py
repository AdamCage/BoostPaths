"""215. Effect sharing with known target and fixed routing."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from boostpaths.prefix_paths.kernel import estimate
from research.prefix214 import run as pilot

OUT = Path("results/215")
source = pilot.source
LAWS = ("shared","flipped","sparse","switch","reverse","null")
MODES = dict(local=(True,0),prefix=(True,-1),common=(True,-2),fixed=(False,0),blend=(False,-1))
SIZES = (2,8,32)
REPS = 128
PAIRS = (("common","separate"),("prefix","local"),("blend","fixed"))
DEPTH = np.array([4]*4)
IDS = np.arange(256)


def signature():
    if pilot.signature()!=json.loads((pilot.OUT/"protocol.json").read_bytes()):
        raise ValueError("214 changed")
    files = ("research/share215/plan.md","research/share215/run.py","results/214/protocol.json",
             "src/boostpaths/prefix_paths/kernel.py","src/boostpaths/subtree_kernel.py")
    return dict(order=list(LAWS),counts=list(SIZES),repeats=REPS,models=[*MODES,"separate"],
                comparisons=list(map(list,PAIRS)),files={f:source.hash_file(f) for f in files})


def jobs():
    return [(v,m,j) for v in LAWS for m in SIZES for j in range(REPS)]


def effect(law):
    a,b,c,d = [2.*((IDS//s)%4>=2)-1. for s in (64,16,4,1)]
    return dict(shared=.4*d,flipped=.4*a*d,sparse=.8*d*(IDS<64),
                switch=.3*(a+b)+.5*b*c+.5*a*c*d,reverse=.7*a*b+.5*d,null=np.zeros(256))[law]


def independent(g,h):
    """Balanced design. Isotropic prior on each centered 3-space, one gate per level."""
    step = np.full(256,.5*g.sum()/(4.+.5*h*256))
    for parents in (1,4,16,64):
        block = 64//parents
        u = g.reshape(parents,4,block).sum(axis=2)
        b = u-u.mean(axis=1,keepdims=True)
        den = 4.+.5*h*block
        z = .5*(.25*np.sum(b*b)/den-3*parents*np.log(den/4.))
        prob = np.exp(-np.logaddexp(0.,-z))
        step += np.repeat((.5*prob/den)*b,block)
    return step


def evaluate(law,m,counts):
    theta = effect(law)
    g,h = counts-.5*m,np.full(len(IDS),.25*m)
    def score(step):
        return dict(mse=float(np.mean((step-theta)**2)),
                    loss=float(np.mean(np.logaddexp(0.,step)-(.5+.25*theta)*step)))
    rows = {}
    for model,(mix,cut) in MODES.items():
        step,q,a,z,w = estimate(IDS,DEPTH,g,h,4.,.5,.5,mix,cut)
        rows[model] = dict(**score(step),weights=w.tolist())
    rows["separate"] = score(independent(g,h[0]))
    return rows


def fit(job):
    law,m,j = job
    seq = [215,LAWS.index(law),m,j]
    counts = np.random.default_rng(seq).binomial(m,.5+.25*effect(law))
    return dict(law=law,m=m,j=j,counts=counts.astype(np.uint8).tobytes().hex(),results=evaluate(law,m,counts))


def tables(rows):
    summaries,contrasts = [],[]
    for job,r in zip(jobs(),rows,strict=True):
        if job!=(r["law"],r["m"],r["j"]):
            raise ValueError(job)
    for law in LAWS:
        for m in SIZES:
            records = [r["results"] for r in rows if (r["law"],r["m"])==(law,m)]
            for model in (*MODES,"separate"):
                scores = [r[model] for r in records]
                prefix = np.nan
                if model in MODES:
                    prefix = np.mean([np.arange(5)@r["weights"] for r in scores])
                summaries.append(dict(law=law,n=256*m,model=model,mse=np.mean([r["mse"] for r in scores]),
                                      loss=np.mean([r["loss"] for r in scores]),prefix=prefix))
            for a,b in PAIRS:
                for k in ("mse","loss"):
                    delta = np.array([r[a][k]-r[b][k] for r in records])
                    contrasts.append(dict(law=law,n=256*m,model=a,rival=b,metric=k,delta=delta.mean(),
                                          se=delta.std(ddof=1)/np.sqrt(REPS),wins=int(sum(delta< -1.e-12)),
                                          losses=int(sum(delta>1.e-12))))
    return dict(means=pd.DataFrame(summaries),effects=pd.DataFrame(contrasts))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
