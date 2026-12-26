"""Exploratory sensitivity analysis of 054. Run from repository root.

The standard report uses committed per-split scores only. --refit checks
the two original panels and rebuilds the two aggregate CSV files.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import hypergeom
from sklearn.model_selection import StratifiedKFold

from boostpaths import label_budget as b

DEST = Path(__file__).resolve().parent
ORIG = Path("results/054")
B = 128
METHODS = ["lgb", "path", "extra", "cat_random", "xgb", "cat_default", "constant"]
POOL = ["extra", "cat_random", "xgb"]
COMPARE = [
    ("path", "lgb"), ("path", "portfolio"), ("path", "cat_default"),
    ("path", "blend3"), ("cat_default", "portfolio"),
    ("blend3", "portfolio"), ("blend3", "cat_default"),
    ("blend3", "extra"), ("blend3", "cat_random"), ("blend3", "xgb"),
]


def sampling(name, n, m):
    """Finite population. Integrate exactly over the training class count."""
    k = np.arange(max(0, B - n + m), min(m, B) + 1)
    weights = hypergeom.pmf(k, n, m, B)
    np.testing.assert_allclose(weights.sum(), 1, atol=1e-12, rtol=0)
    q, p = (m - k) / (n - B), (k + .5) / (B + 1)
    ll = -q * np.log(p) - (1 - q) * np.log1p(-p)
    return dict(task=name, n=n, ones=m, ll_srs_exact=weights @ ll,
                prob_fewer3=weights[np.minimum(k, B - k) < 3].sum(),
                prob_one_class=weights[np.minimum(k, B - k) == 0].sum())


def profiles():
    """Source-order sensitivity before limiting 028 to at most 3,000 rows."""
    data = b.holdout_data
    for name in data.TASKS:
        source = data._SOURCES[name]
        if not (data._CACHE / f"{source.uci_id}.csv").is_file():
            raise FileNotFoundError("Prepare original offline data cache for 028 first")
        x, y = data._encoded(name, data._download(source))
        _, first, groups, counts = np.unique(
            x, axis=0, return_index=True, return_inverse=True, return_counts=True)
        p = np.bincount(groups, weights=y) / counts
        mixed = (p > 0) & (p < 1)
        if mixed.any():
            print(name, "profiles, conflicting, first positives, expected if random, prevalence shift",
                  len(first), mixed.sum(), y[first][mixed].sum(),
                  round(p[mixed].sum(), 4), round(y[first].mean() - p.mean(), 6))


def paired_sample(tr, te, y, i, r):
    """Simple random sample coupled to 054 by exchanging the fewest rows.

    The conditional law given k is uniform by exchangeability of row indices
    in each class and random positions in the original shuffled train set.
    """
    rng = np.random.default_rng(85400000 + 100 * i + r)
    k = rng.hypergeometric(y.sum(), len(y) - y.sum(), B)
    d = int(k - y[tr].sum())
    a, v = tr.copy(), te.copy()
    if d:
        drop = rng.choice(np.flatnonzero(y[a] == (d < 0)), abs(d), replace=False)
        add = rng.choice(np.flatnonzero(y[v] == (d > 0)), abs(d), replace=False)
        a[drop], v[add] = v[add], a[drop]
    np.testing.assert_array_equal(np.sort(np.r_[a, v]), np.arange(len(y)))
    assert y[a].sum() == k
    return a, v


def predict_all(x, y, query, i, r):
    seeds = [b.model_seed(i, r, 0, j) for j in range(4)]
    if np.bincount(y, minlength=2).min() < 3:
        z, _ = b.predict("constant", x, y, query, seeds[3])
        return ({m: z[:, 0] for m in METHODS + ["portfolio", "blend3"]}, "fallback", {})
    folds = list(StratifiedKFold(3, shuffle=True, random_state=54010000 + 100*i + r)
                 .split(x, y))
    margins, cv, lengths = {}, {}, {}
    for m in METHODS:
        j = 0
        if m in b.CONFIG["engines"]:
            raw_cv = np.full((B, len(b.STEPS)), np.nan)
            for f, (train, val) in enumerate(folds):
                raw_cv[val], _ = b.predict(m, x[train], y[train], x[val], seeds[f])
            assert np.isfinite(raw_cv).all()
            risk = b.loss(y, raw_cv)
            j = int(np.argmin(risk[np.asarray(b.STEPS) <= 640]))
            cv[m], lengths[m] = risk[j], b.STEPS[j]
        z, _ = b.predict(m, x, y, query, seeds[3])
        margins[m] = z[:, j]
    winner = min(POOL, key=cv.get)
    margins["portfolio"] = margins[winner]
    p = np.mean([expit(margins[m]) for m in POOL], axis=0)
    margins["blend3"] = logit(p)
    return margins, winner, lengths


def run_pair(job):
    name, x, y, r = job
    i = b.NAMES.index(name)
    tr, te, _ = b.partition(i, r, y)
    a, v = paired_sample(tr, te, y, i, r)
    rows = []
    for design, train, test in [("strat", tr, te), ("srs", a, v)]:
        results, winner, lengths = predict_all(x[train], y[train], x[test], i, r)
        metrics = b.scores(y[test], np.column_stack(list(results.values())))
        for j, m in enumerate(results):
            rows.append(dict(task=name, repeat=r, design=design, pos=int(y[train].sum()),
                             exchanged=len(np.setdiff1d(train, tr)), method=m, chosen=winner,
                             prefix=lengths.get(m, 0),
                             **{k: values[j] for k, values in metrics.items()}))
    return rows


def refit(jobs):
    manifest = json.loads((ORIG / "manifest.json").read_bytes())
    if b.environment() != manifest["environment"] or b.inputs() != manifest["inputs"]:
        raise ValueError("This exact numerical check requires the 054 environment and inputs")
    for m in b.MODULES.values():
        if not all((m._CACHE / f"{s.uci_id}.csv").is_file() for s in m._SOURCES.values()):
            raise FileNotFoundError("Prepare original offline data caches for 028/033 first")
    panels = b.panels()
    sample_data = pd.DataFrame([sampling(name, len(y), int(y.sum())) for _, name, x, y in panels])
    tasks = [(name, x, y, r) for _, name, x, y in panels for r in range(8)]
    rows = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, out in enumerate(pool.map(run_pair, tasks), 1):
            rows.extend(out)
            if i % 24 == 0:
                print(i, "pairs completed", flush=True)
    runs = pd.DataFrame(rows)
    validate(runs)
    runs.to_csv(DEST / "real_runs.csv", index=False, lineterminator="\n")
    sample_data.to_csv(DEST / "real_sampling.csv", index=False, lineterminator="\n")


def validate(runs):
    manifest = json.loads((ORIG / "manifest.json").read_bytes())
    assert sha256((ORIG / "choices.csv").read_bytes()).hexdigest() == manifest["artifacts"]["choices.csv"]
    keys = ["task", "repeat", "method"]
    scores = ["logloss", "brier", "auc"]
    original = pd.read_csv(ORIG / "choices.csv")
    original = original[(original.draw == 0) & (original.cap == 640)]
    original = original[original.method.isin(METHODS + ["portfolio"])].set_index(keys).sort_index()
    assert len(runs) == 42 * 8 * 2 * 9
    assert np.isfinite(runs[scores].to_numpy()).all()
    for d in ["strat", "srs"]:
        data = runs[(runs.design == d) & (runs.method != "blend3")].set_index(keys).sort_index()
        pd.testing.assert_index_equal(original.index, data.index)
        assert runs[(runs.design == d) & (runs.method == "blend3")].groupby(
            ["task", "repeat"]).size().tolist() == [1] * 336
        if d == "strat":
            np.testing.assert_allclose(data[scores], original[scores], atol=1e-12, rtol=0)
            assert (data.xs("portfolio", level="method").chosen ==
                    original.xs("portfolio", level="method").fitted).all()
            mask = data.index.get_level_values("method").isin(b.CONFIG["engines"])
            np.testing.assert_array_equal(data.loc[mask, "prefix"], original.loc[mask, "param"])
            error = (data[scores] - original[scores]).abs().max().max()
            print("Largest absolute error across 054 scores", error)


def agreement():
    """Conditional frequency of choosing the same family on a pair of runs."""
    data = pd.read_csv(ORIG / "choices.csv")
    data = data[(data.cap == 640) & (data.method == "portfolio")]
    subset = data[data.task.isin(b.CONFIG["variance_tasks"])]
    for label, rows, keys in [
        ("all, varied training set and seed", data[data.draw == 0], ["task"]),
        ("12, varied seed only", subset, ["task", "repeat"]),
        ("12, varied training set and seed", subset, ["task", "draw"]),
    ]:
        counts = rows.groupby(keys + ["fitted"]).size().unstack(fill_value=0)
        n = counts.sum(axis=1)
        same = (counts * (counts - 1)).sum(axis=1) / (n * (n - 1))
        print(label, "agreement", same.mean(), "counts of distinct families",
              (counts > 0).sum(axis=1).value_counts().to_dict())


def report():
    runs = pd.read_csv(DEST / "real_runs.csv")
    validate(runs)
    agreement()
    sample = pd.read_csv(DEST / "real_sampling.csv").set_index("task")
    exact = pd.DataFrame([sampling(r.Index, r.n, r.ones) for r in sample.itertuples()]).set_index("task")
    np.testing.assert_allclose(sample, exact, rtol=0, atol=1e-12)
    constants = runs[runs.method == "constant"].join(sample, on="task")
    p = (constants.pos + .5)/(B + 1)
    q = (constants.ones - constants.pos)/(constants.n - B)
    np.testing.assert_allclose(constants.logloss, -q*np.log(p) - (1-q)*np.log1p(-p), atol=1e-12, rtol=0)
    np.testing.assert_allclose(constants.brier, p**2 + (1-2*p)*q, atol=1e-12, rtol=0)
    assert ((runs.chosen == "fallback") == (np.minimum(runs.pos, B - runs.pos) < 3)).all()
    sample["ll_strat"] = runs.query("design=='strat' and method=='constant'").groupby("task").logloss.mean()
    sample["shift"] = sample.ll_srs_exact - sample.ll_strat
    assert len(sample) == 42 and sample["shift"].notna().all()
    print(sample.mean(), sample.sort_values("prob_fewer3").tail(3))
    print("SRS minus strat: min, max; n<=512", sample["shift"].min(), sample["shift"].max(),
          (sample.n <= 512).sum())
    print("SRS fallback rows", runs.query("method=='constant' and chosen=='fallback'")[["task","repeat","pos"]])
    print("Mean exchanged", runs[runs.design == "srs"].exchanged.mean())
    print(runs.groupby(["design", "method"])[["logloss", "brier", "auc"]].mean().round(7))
    print("Paired comparisons by design, equally weighted tasks")
    rng = np.random.default_rng(541954)
    idx = np.hstack([
        rng.choice([b.NAMES.index(n) for n in source.TASKS], (20_000, len(source.TASKS)))
        for source in b.MODULES.values()
    ])
    registry = pd.read_csv("research/development-registry.csv")
    observed = registry[registry.kind == "uci-observed"].task
    contrasts = {}
    for design in ["strat", "srs"]:
        table = runs[runs.design == design].pivot(index=["task", "repeat"], columns="method", values="logloss")
        for a, b_ in COMPARE:
            diff = (table[a] - table[b_]).groupby("task").mean().loc[list(b.NAMES)]
            contrasts[design, a, b_] = diff.values
            obs = diff[diff.index.isin(observed)]
            assert len(obs) == 34
            interval = np.quantile(diff.values[idx].mean(axis=1), [.025, .975])
            print(design, a, "-", b_, "mean, median, wins, harm>0.01, sd, interval, observed, w/o maintenance",
                  round(diff.mean(), 7), round(diff.median(), 7),
                  (diff < 0).sum(), (diff > .01).sum(), round(diff.std(), 7),
                  interval.round(7), round(obs.mean(), 7), round(diff.drop("maintenance").mean(), 7))
        mean_loss = table[POOL].mean(axis=1)
        jensen = mean_loss - table.blend3
        assert jensen.min() > -1e-12
        print("Mean loss of three - blend, mean loss of three - selector",
              jensen.mean(), (mean_loss - table.portfolio).mean())
    for a, b_ in COMPARE:
        diff = contrasts["srs", a, b_] - contrasts["strat", a, b_]
        print("SRS minus strat:", a, "-", b_, diff.mean().round(7),
              np.quantile(diff[idx].mean(axis=1), [.025, .975]).round(7))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--profiles", action="store_true")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    if args.profiles:
        profiles()
    if args.refit:
        refit(args.jobs)
    report()
