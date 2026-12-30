"""188. Reuse bias and controlled scoring under an exact single-step null."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from research.joint115 import run as source
from boostpaths.contrast_kernel import bin_columns
from boostpaths.fork_table import coordinates, dictionary
from boostpaths.fork_kernel import features, grow, leaves
from boostpaths.ratio_kernel import ratio

OUT = Path("results/188")
CASES = ("null","offset","xor","deep")
WIDTHS = (6,24)
REPS = 256
N = 1024


def signature():
    files = ("research/ratio188/run.py","research/ratio188/plan.md","src/boostpaths/ratio_kernel.py",
             "src/boostpaths/subtree_kernel.py","src/boostpaths/fork_table.py","src/boostpaths/fork_kernel.py",
             "env/regularization/uv.lock","results/187/manifest.json")
    return dict(order=list(CASES), widths=list(WIDTHS), reps=REPS, n=N,
                files={p:source.hash_file(p) for p in files})


def jobs():
    return [(t,d,r) for t in CASES for d in WIDTHS for r in range(0,REPS,16)]


def trial(t,d,r):
    seed = [188, d, r]
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(N,d))
    f = .9*x[:,0] if t=="offset" else np.zeros(N)
    signs = np.sign(x)
    interaction = signs[:,0]*signs[:,1]
    truth = {"null": f, "offset": f, "xor": 1.5*interaction,
             "deep": 1.5*interaction+np.where(interaction>0,signs[:,2],signs[:,3])}[t]
    prob = expit(truth)
    y = (rng.random(N)<prob).astype(int)
    p = expit(f)
    g,h = y-p,p*(1.-p)
    grid,cuts = bin_columns(x,96)
    sizes = np.array([len(c)+1 for c in cuts])
    coords = coordinates(sizes)
    a,b = np.arange(N//2),np.arange(N//2,N)
    tests, masks, dims = dictionary(np.arange(d),sizes,seed,"surface")
    nodes,routes,fan = grow(features(grid,coords,a,tests),dims,tests,masks,5,g[a],h[a],
                             np.array([4,4,4]),4.,0.,False,True,True,0.)
    ids = leaves(grid,coords,nodes,routes,fan)
    out = []
    for mode,score in (("reuse",a),("held",b)):
        step, retain, active, z = ratio(ids,fan,f,y,g,h,a,score,np.arange(N),4.,.5,.5,1.)
        update = f+.2*np.clip(step[ids],-4.,4.)
        gain = np.mean(np.logaddexp(0.,f)-prob*f-np.logaddexp(0.,update)+prob*update)
        out.append(dict(mode=mode,logz=float(z),root=float(retain[0]) if len(retain) else 0.,
                        reject=int(z>=np.log(20.)),risk_gain=float(gain)))
    return out


def fit(job):
    t,d,r = job
    return dict(case=t,d=d,start=r,rows=[trial(t,d,k) for k in range(r,r+16)])


def tables(rows):
    points = []
    for key,r in zip(jobs(),rows,strict=True):
        t,d,start = key
        if key!=(r["case"],r["d"],r["start"]) or len(r["rows"])!=16:
            raise ValueError("Invalid group")
        for i,pair in enumerate(r["rows"]):
            if [v["mode"] for v in pair] != ["reuse","held"]:
                raise ValueError("Unpaired")
            points.extend(dict(case=t,d=d,rep=start+i,**v) for v in pair)
    table = pd.DataFrame(points)
    means = table.drop(columns="rep").groupby(["case","d","mode"],as_index=False).mean(numeric_only=True)
    return dict(means=means)


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
