"""Small-label pilot. See pilot_plan.md. Use the environment and patched ABI from 051."""
import argparse
import csv
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from boostpaths import holdout_data, random_sources
from boostpaths.penalty_engines import fit_paths

ROOT = Path(__file__).resolve().parent
REPEATS = 6
TREES = np.array([10, 20, 40, 60, 80])
C = [.001, .01, .1, 1., 10.]
BOOST = dict(
    lgb=("lightgbm", {}),
    path=("lightgbm", {"penalty": .5}),
    zero=("lightgbm", {"penalty": .5, "history": "zero"}),
    shuffle=("lightgbm", {"penalty": .5, "history": "shuffle"}),
    l2_30=("lightgbm", {"l2": 30.}),
    cat=("catboost", {}),
    xgb=("xgboost", {}),
)
PANEL_HASH = (
    "e7f8c889b2711fd54e9dd96731c439d97a8f3dacd2bd4dc56c72291b020736fc",
    "d7d91d0fa71c7256b2e33238199949d196c9639e3797dc8bdc55f520afbb073f",
)


def all_jobs():
    jobs = []
    for panel, module in enumerate((holdout_data, random_sources)):
        digest = hashlib.sha256()
        for i, name in enumerate(module.TASKS):
            x, y = module.load_task(name)
            digest.update(name.encode("ascii") + b"\0")
            digest.update(x.astype("<f8").tobytes())
            digest.update(y.astype("i1").tobytes())
            jobs.append((panel, i, name, x, y))
        assert digest.hexdigest() == PANEL_HASH[panel], digest.hexdigest()
    assert len(jobs) == len({job[2] for job in jobs}) == 42
    return jobs


def scores(method, x, y, tr, query, seed):
    if method == "logit":
        return np.column_stack([
            make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))
            .fit(x[tr], y[tr]).decision_function(x[query]) for c in C])
    engine, args = BOOST[method]
    return fit_paths(engine, x[tr], y[tr], x[query], seed=seed, **args)[:, TREES - 1]


def loss(y, raw):
    return np.logaddexp(0., raw) - y[:, None] * raw


def assess(x, y, tr, te, seed, info):
    assert not np.intersect1d(tr, te).size and np.bincount(y[tr]).min() >= 3
    assert np.unique(y[te]).size == 2
    folds = list(StratifiedKFold(3, shuffle=True, random_state=seed+2).split(x[tr], y[tr]))
    assert np.array_equal(np.sort(np.concatenate([v for _, v in folds])), np.arange(len(tr)))
    fitted, chosen = {}, {}
    for method in [*BOOST, "logit"]:
        out = np.full((len(tr), 5), np.nan)
        for k, (a, v) in enumerate(folds):
            assert not np.intersect1d(a, v).size
            out[v] = scores(method, x, y, tr[a], tr[v], seed+3+k)
        assert np.isfinite(out).all()
        cv = loss(y[tr], out).mean(axis=0)
        chosen[method] = (float(cv.min()), int(cv.argmin()))
        fitted[method] = scores(method, x, y, tr, te, seed+6)
    best = min(("lgb", "cat", "xgb"), key=lambda m: chosen[m][0])
    rows = []
    for policy in ("cv", "80"):
        for method in [*BOOST, *(["logit", "selector"] if policy == "cv" else [])]:
            actual = best if method == "selector" else method
            val, idx = chosen[actual]
            if policy == "80":
                idx = 4
            z = fitted[actual][:, idx]
            rows.append(dict(**info, budget=len(tr), n_test=len(te), positives=int(y[tr].sum()),
                             policy=policy, method=method, fitted=actual,
                             param=(C if actual == "logit" else TREES)[idx],
                             cv_loss=val if policy == "cv" else "",
                             logloss=loss(y[te], z[:, None]).mean(),
                             brier=np.mean((expit(z)-y[te])**2),
                             auc=roc_auc_score(y[te], z), constant=int(np.ptp(z) == 0)))
    return rows


def task(job):
    panel, i, name, x, y = job
    rows = []
    b = 512 if len(y) >= 640 else 128
    for repeat in range(REPEATS):
        seed = 8540000 + 100000 * panel + 100 * i + 10 * repeat
        train, test = next(StratifiedShuffleSplit(1, train_size=b, random_state=seed).split(x, y))
        budgets = [train]
        if b == 512:
            sub, _ = next(StratifiedShuffleSplit(1, train_size=128, random_state=seed+1)
                          .split(x[train], y[train]))
            budgets.insert(0, train[sub])
        for tr in budgets:
            info = dict(panel=(28, 33)[panel], task=name, repeat=repeat, split_seed=seed)
            rows.extend(assess(x, y, tr, test, seed, info))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "pilot_runs.csv")
    args = parser.parse_args()
    jobs = all_jobs()
    rows = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i, batch in enumerate(pool.map(task, jobs), 1):
            rows.extend(batch)
            print(i, batch[0]["task"], len(batch), flush=True)
    with args.out.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
