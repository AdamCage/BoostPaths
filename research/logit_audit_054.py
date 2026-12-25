"""Reproduce the 054 logistic comparator and test numerical sensitivity on warned splits."""
import os
for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from boostpaths import holdout_data, random_sources


ROOT = Path("results/054")
TASKS = holdout_data.TASKS + random_sources.TASKS
GRID = (.001, .01, .1, 1, 10)
BASE = "lbfgs"
ALTERNATIVE = "newton-cholesky"
TOL = {BASE: 1e-9, ALTERNATIVE: 1e-8}


def _fit(x, y, query, solver, stage, events):
    logits = []
    for c in GRID:
        model = make_pipeline(StandardScaler(), LogisticRegression(
            C=c, solver=solver, tol=TOL[solver], max_iter=5000))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(x, y)
            logits.append(model.decision_function(query))
        if caught:
            z = model.decision_function(x)
            resid = expit(z) - y
            grad = np.r_[model[0].transform(x).T @ resid + model[1].coef_[0] / c, resid.sum()]
            for warning in caught:
                events.append(dict(stage=stage, C=c, iterations=int(model[1].n_iter_[0]),
                                   category=warning.category.__name__,
                                   convergence=issubclass(warning.category, ConvergenceWarning),
                                   message=str(warning.message).splitlines()[0],
                                   max_abs_gradient=float(np.max(np.abs(grad)) / len(y))))
    return np.column_stack(logits)


def _loss(y, z):
    return (np.logaddexp(0., z) - y[:, None]*z).mean(axis=0)


def _grid(x, y, tr, te, folds, solver):
    events = []
    z = np.full((len(tr), len(GRID)), np.nan)
    for k, (a, v) in enumerate(folds):
        z[v] = _fit(x[tr[a]], y[tr[a]], x[tr[v]], solver, f"fold_{k}", events)
    final = _fit(x[tr], y[tr], x[te], solver, "refit", events)
    if not np.isfinite(z).all() or not np.isfinite(final).all():
        raise ValueError("Missing or non-finite logits")
    cv, test = _loss(y[tr], z), _loss(y[te], final)
    best = int(cv.argmin())
    return dict(cv=cv.tolist(), test=test.tolist(), selected_C=GRID[best],
                selected_loss=float(test[best]), warnings=events)


def _task(job):
    name, runs = job
    mod = holdout_data if name in holdout_data.TASKS else random_sources
    path = mod._CACHE / f"{mod._SOURCES[name].uci_id}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Prepare the pinned UCI snapshot first: {path}")
    x, y = mod.load_task(name)
    output = []
    with threadpool_limits(limits=1):
        for r, row in enumerate(runs):
            seed = 54000000 + 100*TASKS.index(name) + r
            tr, te = next(StratifiedShuffleSplit(1, train_size=128, random_state=seed).split(x, y))
            folds = list(StratifiedKFold(3, shuffle=True, random_state=seed+10000).split(x[tr], y[tr]))
            if (row["train_hash"] != sha256(tr.astype("<i8").tobytes()).hexdigest()
                    or row["n_eval"] != len(te) or row["n_positive"] != int(y[tr].sum())):
                raise ValueError(f"Split mismatch {name} {r}")
            ref = _grid(x, y, tr, te, folds, BASE)
            cv, test = np.asarray(row["cv"]), np.asarray(row["logloss"])
            cv_error = np.abs(cv - ref["cv"])
            test_error = np.abs(test - ref["test"])
            best = int(cv.argmin())
            entry = dict(task=name, repeat=r, cv_error=float(cv_error.max()),
                         test_error=float(test_error.max()), original_loss=float(test[best]),
                         selected_changed=GRID[best] != ref["selected_C"])
            if ref["warnings"]:
                alt = _grid(x, y, tr, te, folds, ALTERNATIVE)
                entry.update(lbfgs=ref, alternative=alt,
                             max_cv_change=float(np.max(np.abs(alt["cv"] - cv))),
                             max_test_change=float(np.max(np.abs(alt["test"] - test))),
                             alternative_selected_changed=GRID[best] != alt["selected_C"],
                             selected_loss_change=float(alt["selected_loss"] - test[best]))
            output.append(entry)
    return output


def _runs(folder):
    source = ROOT / "prefixes.jsonl.gz"
    if sha256(source.read_bytes()).hexdigest() != json.loads((ROOT/"manifest.json").read_bytes())["artifacts"][source.name]:
        raise ValueError("Prefix archive checksum mismatch")
    saved = {}
    with gzip.open(source, "rt", encoding="utf-8") as file:
        for line in file:
            rows = json.loads(line)
            name, r = rows[0]["task"], rows[0]["repeat"]
            if folder:
                actual = json.loads((folder / f"{name}-{r}.json").read_bytes())
                if actual != rows:
                    raise ValueError(f"Checkpoint changed for {name} {r}")
            candidates = [row for row in rows if row["method"] == "logit" and row["draw"] == 0]
            if len(candidates) != 1 or (name, r) in saved:
                raise ValueError("Duplicate or missing logit row")
            saved[name, r] = candidates[0]
    if len(saved) != 336:
        raise ValueError("Expected 336 splits")
    return [(t, [saved[t, r] for r in range(8)]) for t in TASKS]


def audit(folder, jobs):
    work = _runs(folder)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = [r for result in pool.map(_task, work) for r in result]
    affected = [r for r in rows if "lbfgs" in r]
    events = [w for r in affected for w in r["lbfgs"]["warnings"]]
    alt_events = [w for r in affected for w in r["alternative"]["warnings"]]
    losses = np.asarray([r["original_loss"] for r in rows])
    changes = np.asarray([r.get("selected_loss_change", 0.) for r in rows])
    return dict(stage=54, splits=len(rows), grid=GRID, tolerances=TOL, max_iter=5000,
                original_solver=BASE, alternative_solver=ALTERNATIVE,
                original_fits=len(rows)*4*len(GRID), alternative_fits=len(affected)*4*len(GRID),
                compared_values_per_matrix=len(rows)*len(GRID),
                max_replay_cv_error=max(r["cv_error"] for r in rows),
                max_replay_test_error=max(r["test_error"] for r in rows),
                replay_selected_changes=sum(r["selected_changed"] for r in rows),
                warned_splits=len(affected), warnings=len(events),
                convergence_warnings=sum(w["convergence"] for w in events),
                warnings_at_selected_C=sum(w["C"] == r["lbfgs"]["selected_C"]
                                           for r in affected for w in r["lbfgs"]["warnings"]),
                alternative_warnings=len(alt_events),
                changed_C=sum(r["alternative_selected_changed"] for r in affected),
                max_abs_cv_change=max((r["max_cv_change"] for r in affected), default=0.),
                max_abs_test_change=max((r["max_test_change"] for r in affected), default=0.),
                max_abs_selected_change=float(np.abs(changes).max()),
                original_mean=float(losses.mean()), sensitivity_mean=float((losses+changes).mean()),
                mean_change=float(changes.mean()), affected=affected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-runs", type=Path, help="Also compare every checkpoint to the archive")
    parser.add_argument("--out", type=Path, default=ROOT/"logit.json")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = audit(args.from_runs, args.jobs)
    payload = (json.dumps(result, indent=2, allow_nan=False, sort_keys=True)+"\n").encode()
    if args.check:
        if payload != args.out.read_bytes():
            raise ValueError("Logistic sensitivity results changed")
    else:
        args.out.write_bytes(payload)
    print(json.dumps({k: v for k, v in result.items() if k != "affected"}, indent=2))


if __name__ == "__main__":
    main()
