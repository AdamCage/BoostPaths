"""Audit public 061 data and optional post hoc first/last sensitivity. No writes."""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "maxbias"
sys.path.insert(0, str(HERE))
import study  # Configure the paths and single-thread environment first.

# isort: split
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


def representatives(i, y):
    """Keep the original group order and change only each group's representative."""
    task, response, drop, label = study.novel.SPECS[i]
    d = pd.read_csv(study.novel.CACHE / f"{i}.csv", dtype=str, na_values=["?"]).dropna()
    x = d.drop(columns=[response, *drop])
    keys = list(map(tuple, x.to_numpy()))
    labels = d[response].map(label).to_numpy(dtype=np.int64)
    first, last, totals = {}, {}, {}
    for key, value in zip(keys, labels, strict=True):
        first.setdefault(key, value)
        last[key] = value
        totals.setdefault(key, set()).add(value)
    a = np.array(list(first.values()))
    b = np.array(list(last.values()))
    np.testing.assert_array_equal(a, y)
    conflict = np.array([len(v) > 1 for v in totals.values()])
    print(
        task,
        "rows, y changes, unique X, conflicts, first/last positives in conflicts, total:",
        len(d),
        np.count_nonzero(np.diff(labels)),
        len(a),
        conflict.sum(),
        a[conflict].sum(),
        b[conflict].sum(),
        a.sum(),
        b.sum(),
        flush=True,
    )
    return b


def refit(job, y, fold_seed):
    from boostpaths.maxbias import MaxBiasBoost
    from boostpaths.search import SearchBoost

    _, task, r, n, x, _, tr, te, _, seed = job
    cv = StratifiedKFold(3, shuffle=True, random_state=fold_seed)
    folds = list(cv.split(x[tr], y[tr]))
    row = {"task": task, "repeat": r, "B": n}
    models = {
        "FB": SearchBoost(policy="profile", center=True, seed=seed),
        "Max": MaxBiasBoost(seed=seed),
    }
    for name, model in models.items():
        model.fit(x[tr], y[tr], folds=folds)
        for field, z in (
            ("loss", model.decision_function(x[te])),
            ("raw_loss", model.raw_margin(x[te])),
        ):
            row[name + "_" + field] = np.mean(np.logaddexp(0.0, z) - y[te] * z)
    return row


def audit_development():
    """Two known development sources, originally published as part of 028."""
    from boostpaths import holdout_data as hd

    for task in ("haberman", "spam"):
        source = hd._SOURCES[task]
        if not (hd._CACHE / f"{source.uci_id}.csv").is_file():
            raise FileNotFoundError(f"Missing development source {task}")
        x, y = hd._encoded(task, hd._download(source))
        _, first, inv = np.unique(x, axis=0, return_index=True, return_inverse=True)
        last = len(y) - 1 - np.unique(x[::-1], axis=0, return_index=True)[1]
        conflict = np.unique(inv[y != y[first[inv]]])
        rng = np.random.default_rng(280000 + source.uci_id)
        chosen = first.argsort()[rng.permutation(len(first))[:3000]]
        np.testing.assert_array_equal(y[first[chosen]], hd.load_task(task)[1])
        c = np.intersect1d(conflict, chosen)
        print(
            task,
            "conflicts in development, first/last positives:",
            len(c),
            y[first[c]].sum(),
            y[last[c]].sum(),
        )


def main(replay):
    # Fail locally rather than downloading a source in this audit.
    ids = list(study.novel.SPECS)
    if not all((study.novel.CACHE / f"{i}.csv").is_file() for i in ids):
        raise FileNotFoundError(
            "Prepare the 12 public 061 sources using research/maxbias/novel.py"
        )
    jobs = list(study.jobs("new"))
    archive = study.read(HERE / "new.csv")
    main_max = archive.query("B == 128 and model == 'Max'")
    for metric in ("alpha", "zero"):
        print(
            metric,
            "unweighted and weighted by reached levels:",
            main_max[metric].mean(),
            np.average(main_max[metric], weights=main_max.levels),
        )
    for method in ("Max", "Shuffle"):
        d = archive.query("B == 128 and model == @method")
        print(method, "trials + inner:", (d.trials + d.inner).sum())
    selected = archive.query("B == 128 and model in ['Max', 'FB']")
    selected = selected.set_index(["task", "repeat", "model"])
    tasks = {study.novel.SPECS[i][0]: i for i in ids}
    for _, task, _, _, x, y, *_ in jobs[::12]:
        assert len(np.unique(x.astype("f4"), axis=0)) == len(y)
    last, results = {}, []
    for job in jobs:
        _, task, r, n, x, y, tr, te, _, seed = job
        if n != 128:
            continue
        if task == "concrete":
            recipes = set(map(tuple, x[tr, :-1]))
            print(
                task,
                r,
                "same recipe:",
                sum(tuple(v) in recipes for v in x[te, :-1]),
                len(te),
            )
        if task == "balance":
            seen = set(map(tuple, x[tr]))
            print(
                task,
                r,
                "mirror:",
                sum(tuple(v[[2, 3, 0, 1]]) in seen for v in x[te]),
                len(te),
            )
        i = tasks[task]
        if i not in (14, 30, 165):
            continue
        if i not in last:
            last[i] = representatives(i, y)
        if not replay:
            continue
        fold_seed = 61071000 + 6 * ids.index(i) + r
        assert seed == 1610000000 + 32768 * (fold_seed - 61071000)
        for policy, labels in (("first", y), ("last", last[i])):
            row = refit(job, labels, fold_seed)
            row["policy"] = policy
            for name in ("FB", "Max"):
                for metric in ("loss", "raw_loss"):
                    if policy == "first":
                        np.testing.assert_allclose(
                            row[name + "_" + metric],
                            selected.loc[(task, r, name), metric],
                            rtol=0.0,
                            atol=1e-10,
                        )
            results.append(row)
    if replay:
        frame = pd.DataFrame(results)
        for metric in ("loss", "raw_loss"):
            delta = frame["Max_" + metric] - frame["FB_" + metric]
            grouped = delta.groupby([frame.task, frame.policy]).mean().unstack()
            print(metric, grouped.to_string(float_format=lambda z: f"{z:.8f}"))
            base = selected[metric].unstack().groupby("task").mean()
            total = base.Max - base.FB
            for policy in ("first", "last"):
                total.loc[grouped.index] = grouped[policy]
                print(policy, "panel mean Max - FB", total.mean())


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--refit", action="store_true")
    arg.add_argument("--development", action="store_true")
    args = arg.parse_args()
    main(args.refit)
    if args.development:
        audit_development()
