"""180. A known partition with signal hidden below a null ancestor."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.special import expit
from boostpaths.subtree_kernel import integrate
from research.joint115 import run as source

OUT = Path("results/180")
CASES = ("null", "root", "blind", "weak", "dense")
SIZES = (4, 16, 64)
METHODS = ("leaf", "full", "local", "nested", "half")
REPS = 512
RIDGE = 2.
FAN = np.array([2, 2, 2], np.int64)


def signature():
    files = ("research/branches180/run.py", "research/branches180/plan.md",
             "src/boostpaths/subtree_kernel.py")
    return dict(order=list(CASES), sizes=list(SIZES), methods=list(METHODS), reps=REPS, ridge=RIDGE,
                fan=FAN.tolist(), files={f: source.hash_file(f) for f in files})


def truth(case):
    a, b, c = 2*((np.arange(8)[None, :] >> np.array([2, 1, 0])[:, None]) % 2)-1
    return expit(dict(null=0.*a, root=1.*a, blind=a*b*c, weak=.35*a*b*c,
                      dense=.65*(a+b+c))[case])


def jobs():
    return [(t, n) for t in CASES for n in SIZES]


def full(g, h):
    # Every active split passes under a prior approaching 1.
    return integrate(np.arange(8), FAN, g, h, RIDGE, 1., 1.-1.e-15, False)[0]


def fit(job):
    t, n = job
    q = truth(t)
    rng = np.random.default_rng([180, CASES.index(t), n])
    rows = []
    for rep in range(REPS):
        g = rng.binomial(n, q)-n*.5
        h = np.full(8, n*.25)
        losses, roots = {}, {}
        for m in METHODS:
            if m == "leaf":
                v = g/(RIDGE+h)
            elif m == "full":
                v = full(g, h)
            else:
                v, w, _, _ = integrate(np.arange(8), FAN, g, h, RIDGE, .5 if m == "half" else 1.,
                                       .5, m != "local")
                roots[m] = float(w[0])
            losses[m] = float(np.mean(np.logaddexp(0., v)-q*v))
        rows.append(dict(rep=rep, risk=losses, root=roots))
    return dict(case=t, size=n, records=rows)


def tables(rows):
    reports, effects = [], []
    for (t, n), r in zip(jobs(), rows, strict=True):
        if (r["case"], r["size"]) != (t, n) or [a["rep"] for a in r["records"]] != list(range(REPS)):
            raise ValueError("Invalid archive")
        df = pd.DataFrame([a["risk"] for a in r["records"]])
        roots = pd.DataFrame([a["root"] for a in r["records"]])
        for m in METHODS:
            reports.append(dict(case=t, n=n, model=m, logloss=df[m].mean(), se=df[m].sem(),
                                root=roots[m].mean() if m in roots else np.nan))
        for a, b in (("nested", "local"), ("nested", "leaf"), ("half", "nested"), ("nested", "full")):
            d = df[a]-df[b]
            effects.append(dict(case=t, n=n, model=a, rival=b, delta=d.mean(), se=d.sem()))
    return dict(means=pd.DataFrame(reports), effects=pd.DataFrame(effects))


if __name__ == "__main__":
    source.run(OUT, signature, jobs, fit, tables)
