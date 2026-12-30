"""159. Exact population risk and the order-four logit floor."""
from pathlib import Path
import time

from research.joint115 import run as source
from boostpaths.duo_table import DuoTableBoost, GridTree
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import t


OUT = Path("results/159")
MODES = ("duo", "grid", "screened")
LAWS = ("chain", "xor", "additive")
SEEDS = range(159002, 159050)
WIDTHS = (5, 9)
N, LIMIT = 8192, 32


def signature():
    files = ("research/order159/plan.md", "research/order159/run.py", "results/157/protocol.json",
             "src/boostpaths/branch_table.py", "src/boostpaths/duo_table.py",
             "src/boostpaths/partition_table.py", "src/boostpaths/compact_six.py",
             "src/boostpaths/pathcontrast.py", "src/boostpaths/contrast_kernel.py",
             "research/joint115/run.py", "env/regularization/uv.lock")
    return dict(n=N, limit=LIMIT, widths=list(WIDTHS), seeds=list(SEEDS), laws=list(LAWS),
                methods={m: DuoTableBoost(n_estimators=LIMIT, mode=m).get_params() for m in MODES},
                sources={p: source.hash_file(p) for p in files})


def jobs():
    return [(w, law, s, m) for w in WIDTHS for law in LAWS for s in SEEDS for m in MODES]


def population(w, law):
    x = 2*((np.arange(1 << w)[:, None] >> np.arange(w)) & 1)-1
    u = np.cumprod(x[:, :5], axis=1)
    if law == "chain":
        p = .5+.16*u[:, 1]+.07*u[:, 2]+.055*u[:, 3]+.19*u[:, 4]
    elif law == "xor":
        p = .5-.35*u[:, 1]
    elif law == "additive":
        p = expit(x[:, :5] @ np.array([1., .8, -.6, .4, .2]))
    else:
        raise ValueError(law)
    return x, p, u[:, 4]


def risk(f, p):
    return float(np.mean(np.logaddexp(0., f)-p*f))


def optimal(p, u):
    """Solve the first-order conditions on the one-dimensional dual domain."""
    lo, hi = np.max(np.where(u > 0, -p, p-1.)), np.min(np.where(u > 0, 1.-p, p))
    for _ in range(55):
        mid = (lo+hi)*.5
        if np.mean(u*logit(p+mid*u)) > 0.:
            hi = mid
        else:
            lo = mid
    f = logit(p+u*((lo+hi)*.5))
    if abs(np.mean(u*f)) > 1e-12:
        raise ValueError("Dual solution failed")
    return f


def fit(job):
    w, law, s, name = job
    x, p, u = population(w, law)
    rng = np.random.default_rng([s, w])
    i = rng.integers(len(p), size=N)
    y = (rng.random(N) < p[i]).astype(int)
    start = time.process_time()
    model = DuoTableBoost(n_estimators=LIMIT, mode=name, random_state=s)
    model.fit(x[i], y, validation_indices=np.arange(N//4))
    cpu = time.process_time()-start
    f = model.decision_function(x)
    a, phi = model.explain(x[:8], reference=x[-1])
    supports, hits = [], []
    for _, _, _, trees in model.estimators_:
        count = 0
        for tree in trees:
            cols = ({c for j, k, _, _ in tree.gates for c in (j, k) if c >= 0}
                    if isinstance(tree, GridTree) else {j for j, _, _ in tree.gates})
            count += set(range(5)) <= cols
            supports.append(len(cols))
        hits.append(count)
    return dict(width=w, law=law, seed=s, model=name, logloss=risk(f, p), floor=risk(optimal(p, u), p),
                bayes=risk(logit(p), p), error=float(abs(a+phi.sum(1)-f[:8]).max()),
                support=max(supports), hits=sum(hits), weighted=float(model.weights_ @ hits),
                coefficient=float(np.mean(f*u)), cpu=cpu,
                design=source.digest(i, y, x, p), raw=source.digest(f), terms=source.digest(phi))


def tables(rows):
    designs = {}
    for key, r in zip(jobs(), rows, strict=True):
        if (key != tuple(r[k] for k in ("width", "law", "seed", "model"))
                or designs.setdefault(key[:3], r["design"]) != r["design"]
                or not 0 <= r["error"] < 1e-10 or not 0 <= r["bayes"] <= r["logloss"]+1e-12
                or r["support"] > (4 if r["model"] == "duo" else 5)
                or not r["hits"] and (r["logloss"] < r["floor"]-1e-10 or abs(r["coefficient"]) > 1e-12)):
            raise ValueError(("Invalid trial", key))
    frame = pd.DataFrame(rows)
    frame["below"] = frame.logloss < frame.floor-1e-10
    frame["gap"] = frame.logloss-frame.floor
    means = []
    for (w, law, model), data in frame.groupby(["width", "law", "model"]):
        gap = data.gap.mean()
        radius = t.ppf(.975, len(data)-1)*data.gap.sem()
        means.append(dict(width=w, law=law, model=model, bayes=data.bayes.mean(), floor=data.floor.mean(),
                          logloss=data.logloss.mean(), gap=gap, low=gap-radius, high=gap+radius,
                          below=data.below.sum(), any_hit=(data.hits > 0).sum(), weighted=data.weighted.mean(),
                          coefficient=data.coefficient.mean(), error=data.error.max()))
    return dict(means=pd.DataFrame(means))


if __name__ == "__main__":
    source.run(OUT, signature, jobs, fit, tables)
