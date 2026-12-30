"""147. Propagation of pilot centering under explicit mixture shifts."""
from pathlib import Path
from itertools import product

from research.joint115 import run as source
from boostpaths.split_transfer import TransferSplitBoost
import numpy as np
import pandas as pd
from scipy.stats import t


OUT = Path("results/147")
ARMS = ("profile", "fixed", "stop", "proposal", "dictionary", "axis")
STEPS = (1, 4, 16, 64)
SEEDS = range(147001, 147129)
LEVELS = (.125, .5, .875)
SHIFTS = (-.2, 0., .2)


def jobs():
    return list(product(LEVELS, SHIFTS, SEEDS))


def estimator(name, seed, ordered=True):
    return TransferSplitBoost(n_estimators=64, depth=2, random_state=seed,
                              pilot_size=400 if ordered else None,
                              mode="axis" if name == "axis" else "single",
                              selection=name if name not in ("axis", "stop") else "profile",
                              stop=name == "stop")


def signature():
    files = ("research/shift147/plan.md", "research/shift147/run.py", "research/joint115/run.py",
             "src/boostpaths/split_transfer.py", "src/boostpaths/adaptive_split.py",
             "src/boostpaths/adaptive_kernel.py", "results/142/manifest.json", "env/regularization/uv.lock")
    return dict(levels=list(LEVELS), shifts=list(SHIFTS), seeds=list(SEEDS), steps=list(STEPS),
                settings={m: estimator(m, 0).get_params() for m in ARMS},
                files={p: source.hash_file(p) for p in files})


def design(q, shift, seed):
    test = np.array(list(product((-1., 1.), repeat=3)))
    z = test[:, 1]*test[:, 2]
    na = np.full(8, 50)
    nb = np.rint(256*np.where(z > 0., q, 1-q)).astype(int)
    a = .5+.08*test[:, 0]+.2*z
    b = a+shift
    n = na+nb
    weights = n/n.sum()
    truth = (na*a+nb*b)/n
    x = np.concatenate([np.repeat(test, na, axis=0), np.repeat(test, nb, axis=0)])
    p = np.concatenate([np.repeat(a, na), np.repeat(b, nb)])
    rng = np.random.default_rng([seed, LEVELS.index(q), SHIFTS.index(shift)])
    y = (rng.random(len(x)) < p).astype(int)
    return x, y, test, weights, truth


def score(m, test, w, truth):
    z = m._input(test)
    logits = np.full(len(test), m.intercept_)
    risks, levels = [], 0
    for i, tree in enumerate(m.estimators_, 1):
        logits += tree.predict_standardized(z)
        levels += len(tree.kind)
        if i in STEPS:
            risks.append(float(w @ (np.logaddexp(0., logits)-truth*logits)))
    base, phi = m.explain(test, reference=test[0])
    error = float(abs(base+phi.sum(1)-logits).max())
    root = m.estimators_[0].kind
    return dict(risks=risks, levels=levels, kind=int(root[0]) if len(root) else 0,
                error=error, digest=source.digest(phi, logits))


def fit(job):
    q, s, seed = job
    x, y, test, w, truth = design(q, s, seed)
    scores = {m: score(estimator(m, seed).fit(x, y), test, w, truth) for m in ARMS}
    bayes = float(-w @ (truth*np.log(truth)+(1-truth)*np.log1p(-truth)))
    return dict(q=q, shift=s, seed=seed, data_hash=source.digest(x, y, truth, w),
                bayes=bayes, scores=scores)


def contrast(d):
    half = t.ppf(.975, len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
    return dict(n=len(d), delta=d.mean(), low=d.mean()-half, high=d.mean()+half,
                wins=int((d < -1e-12).sum()), losses=int((d > 1e-12).sum()))


def tables(rows):
    results = []
    for job, r in zip(jobs(), rows, strict=True):
        if job != (r["q"], r["shift"], r["seed"]) or set(r["scores"]) != set(ARMS):
            raise ValueError("Incomplete simulation")
        for arm in ARMS:
            a = r["scores"][arm]
            if (not 0 <= a["error"] <= 1e-8 or not 0 <= a["levels"] <= 128
                    or not 0 <= a["kind"] <= 5 or len(a["risks"]) != 4
                    or not all(r["bayes"]-1e-12 <= v < np.inf for v in a["risks"])):
                raise ValueError("Invalid prediction")
            results.append(dict(q=job[0], shift=job[1], seed=job[2], model=arm, bayes=r["bayes"],
                                multi=a["kind"] > 1, levels=a["levels"], error=a["error"],
                                **{f"risk{i}": v for i, v in zip(STEPS, a["risks"], strict=True)}))
    df = pd.DataFrame(results)
    fields = [f"risk{i}" for i in STEPS]
    means = df.groupby(["q", "shift", "model"], sort=False).agg(
        {**dict.fromkeys([*fields, "multi", "levels", "bayes"], "mean"), "error": "max"})
    effects = []
    for step in STEPS:
        pivot = df.pivot(index=["q", "shift", "seed"], columns="model", values=f"risk{step}")
        d = pivot.profile-pivot.fixed
        for (q, s), v in d.groupby(level=["q", "shift"]):
            effects.append(dict(q=q, shift=s, step=step, **contrast(v)))
        combined = (d.loc[(.125, .2)]+d.loc[(.875, -.2)])/2
        effects.append(dict(q="joint", shift="opposed", step=step, **contrast(combined)))
    summary = pd.DataFrame(effects)
    primary = summary[(summary.step == 16) & (summary.q == "joint")].copy()
    primary["passed"] = primary.high < 0
    return dict(cells=means.reset_index(), effects=summary, means=primary)


if __name__ == "__main__":
    source.run(OUT, signature, jobs, fit, tables)
