"""190. Measure recovery of hidden parity targets using the same final histogram budget."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit

from boostpaths.bit_screen import screened
from boostpaths.fork_kernel import features, grow, leaves
from boostpaths.fork_table import coordinates
from boostpaths.contrast_kernel import bin_columns
from boostpaths.ratio_kernel import ratio
from research.joint115 import run as source

OUT = Path("results/190")
REPS = 128
N = 2048
ORDERS = (0,2,3,4)
WIDTHS = (12,24)
MODES = {"random":0.,"mixed":.5,"ranked":1.}


def signature():
    files = ("research/route190/run.py","research/route190/plan.md","src/boostpaths/bit_screen.py",
             "src/boostpaths/fork_table.py","src/boostpaths/fork_kernel.py","src/boostpaths/ratio_kernel.py")
    return dict(order=list(ORDERS),widths=list(WIDTHS),reps=REPS,n=N,modes=MODES,
                files={p:source.hash_file(p) for p in files})


def jobs():
    return [(d,k,r) for d in WIDTHS for k in ORDERS for r in range(0,REPS,8)]


def trial(d,k,r):
    seed = [190,d,r]
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(N,d))
    target = np.sort(rng.choice(d,k,replace=False))
    eta = 1.5*np.sign(x[:,target]).prod(axis=1) if k else np.zeros(N)
    p = expit(eta)
    y = (rng.random(N)<p).astype(int)
    g,h = y-.5,np.full(N,.25)
    grid,cuts = bin_columns(x,96)
    sizes = np.array([len(c)+1 for c in cuts])
    coords = coordinates(sizes)
    a,b = np.arange(N//2),np.arange(N//2,N)
    result = {}
    for mode,fraction in MODES.items():
        tests,masks,dims = screened(grid,coords,np.arange(d),sizes,a,g,h,seed,4.,fraction)
        nodes,routes,fan = grow(features(grid,coords,a,tests),dims,tests,masks,5,g[a],h[a],
                                np.array([4,4,4]),4.,0.,False,True,True,0.)
        ids = leaves(grid,coords,nodes,routes,fan)
        step,retain,active,z = ratio(ids,fan,np.zeros(N),y,g,h,a,b,np.arange(N),4.,.5,.5,1.)
        update = .2*step[ids]
        def match(test):
            return bool(k and test[0]==k and np.array_equal(np.sort(test[1:k+1]),target))
        gain = np.log(2)-np.mean(np.logaddexp(0.,update)-p*update)
        result[mode] = dict(candidates=len(tests),found=int(any(map(match,tests))),
                            chosen=int(len(nodes)>0 and match(nodes[0])),reject=int(z>=np.log(20.)),
                            gain=float(gain),logz=float(z))
    return result


def fit(job):
    d,k,start = job
    return dict(width=d,degree=k,start=start,rows=[trial(d,k,r) for r in range(start,start+8)])


def tables(rows):
    points = []
    for key,r in zip(jobs(),rows,strict=True):
        d,k,start = key
        if key!=(r["width"],r["degree"],r["start"]) or len(r["rows"])!=8:
            raise ValueError("Invalid group")
        for i,v in enumerate(r["rows"]):
            if (set(v)!=set(MODES) or len({a["candidates"] for a in v.values()})!=1
                    or any(a["found"]<a["chosen"] for a in v.values())):
                raise ValueError("Unequal menus")
            points.extend(dict(width=d,degree=k,rep=start+i,mode=m,**a) for m,a in v.items())
    df = pd.DataFrame(points)
    means = df.drop(columns="rep").groupby(["degree","width","mode"],as_index=False).mean(numeric_only=True)
    return dict(means=means)


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
