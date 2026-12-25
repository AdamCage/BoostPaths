"""029: decompose the exploratory win on 028 without reselecting a profile."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.special import log_expit

from . import holdout as h
from .holdout_data import TASKS, load_task
from .selection import csv_bytes, digest

ORIGIN = Path("results/028")
REPS = 64
J, L, B = (h.METHODS.index(m) for m in ("shuffle", "lightgbm", "standard"))
PARTS = ("shuffle_draw", "permuted_center", "zero_penalty", "settings",
         "builder_and_tuning", "lgb_draw")


def fresh_seeds(i, fold, method):
    first = 29_000_000 + 10_000*i + 100*fold + 500_000*(method == "lightgbm")
    return range(first, first+REPS)


def fit_block(task):
    name, f, choices, previous = task
    X, y = load_task(name)
    tr, te, seed = h.split_info(name, y, f)
    A, target, V = X[tr], y[tr], X[te]

    def predict(method, p, k, state):
        model = h.fit(method, p, A, target, state, int(h.PREFIX[k]))
        if method == "lightgbm":
            return h.engines.margin(method, model, V)
        return model.margin(V)

    panels = []
    for m in (J, L):
        p, k = choices[m]
        method = h.METHODS[m]
        original = predict(method, p, k, seed+4)
        np.testing.assert_allclose(previous[m], original, rtol=0., atol=1e-12)
        seeds = fresh_seeds(TASKS.index(name), f, method)
        fixed = p % 3 == 0 if m == J else p % 3 != 1
        if fixed:
            first = predict(method, p, k, seeds[0])
            np.testing.assert_array_equal(original, first)
            panels.append(np.tile(first, (REPS, 1)))
        else:
            panels.append(np.stack([predict(method, p, k, s) for s in seeds]))
    p, k = choices[J]
    # The standard profile with index p would introduce a nonzero gain cutoff.
    zero = predict("zero", p, k, seed+4)
    ordinary = predict("standard", p-p % 3, k, seed+4)
    if p % 3 == 0:
        np.testing.assert_array_equal(ordinary, zero)
        np.testing.assert_array_equal(ordinary, previous[J])
    return np.vstack((*panels, zero, ordinary))


def cost(choices):
    stochastic = int(choices[J][0] % 3 != 0) + int(choices[L][0] % 3 == 1)
    return 2 + 2 + stochastic*REPS + (2-stochastic)


def losses(z, y):
    return -log_expit(z*(2*y-1))


def ensemble_loss(z, y):
    return np.log(len(z))-np.logaddexp.reduce(-losses(z, y), axis=0)


def decompose(y, previous, panel):
    if (previous.shape != (5, len(y)) or panel.shape != (2*REPS+2, len(y))
            or not np.isfinite(panel).all() or not np.isfinite(previous).all()):
        raise ValueError("Invalid prediction panel")
    s, l, b = losses(previous[[J, L, B]], y)
    expanded = losses(panel, y)
    a, d = expanded[:REPS], expanded[REPS:2*REPS]
    z, u = expanded[-2:]
    # Identical runs must tie exactly, even after 64 floating-point additions.
    sa = a[0] + (a - a[0]).mean(axis=0)
    ld = d[0] + (d - d[0]).mean(axis=0)
    chain = (s, sa, z, u, b, ld, l)
    parts = dict(zip(PARTS, (x-y for x, y in zip(chain, chain[1:])), strict=True))
    np.testing.assert_allclose(sum(parts.values()), s-l, atol=1e-12, rtol=0.)
    return dict(observed=s-l, fresh=sa-ld, **parts, S=s, L=l, S_mean=sa, L_mean=ld,
                S_ensemble=ensemble_loss(panel[:REPS], y),
                L_ensemble=ensemble_loss(panel[REPS:2*REPS], y),
                matched_zero=z, unpenalized=u, standard=b), a, d


def average(values):
    out = {k: v.mean() for k, v in values.items()}
    np.testing.assert_allclose(sum(out[k] for k in PARTS), out["observed"], atol=1e-12, rtol=0.)
    return out


def describe(rows, per_seed):
    def stats(x):
        return dict(mean=x.mean(), sd=x.std(ddof=1),
                    q025=np.quantile(x, .025), q975=np.quantile(x, .975))

    rng = np.random.default_rng(29001)
    idx = rng.integers(len(rows), size=(20_000, len(rows)))
    summary = {}
    for key in ("observed", "fresh", *PARTS, "S", "L", "S_mean", "L_mean",
                "matched_zero", "unpenalized", "standard", "S_ensemble", "L_ensemble",
                "remove_best_row"):
        vals = np.array([r[key] for r in rows])
        loo = {r["task"]: (vals.sum()-x)/(len(vals)-1) for r, x in zip(rows, vals)}
        low, high = np.quantile(vals[idx].mean(axis=1), [.025, .975])
        summary[key] = dict(mean=vals.mean(), low=low, high=high, loo=loo)
        if key in ("observed", "fresh", *PARTS, "remove_best_row"):
            summary[key].update(negative=int((vals < 0).sum()), ties=int((vals == 0).sum()))
    result = {"effects": summary, "primary": summary["fresh"]["mean"]}
    for key, keep in (("all", np.ones(len(rows), bool)),
                      ("diabetes", np.array([r["task"] == "diabetes" for r in rows])),
                      ("others", np.array([r["task"] != "diabetes" for r in rows]))):
        a, b = per_seed[keep].mean(axis=0)
        ref = np.mean([r["observed"] for r, k in zip(rows, keep) if k])
        result[key] = dict(shuffle=stats(a), lightgbm=stats(b), difference=stats(a-b),
                           originally=ref, beats_original=int(((a-b) < ref).sum()),
                           beats_lightgbm=int((a < b).sum()))
    return result


def work():
    with np.load(ORIGIN/"panel.npz", allow_pickle=False) as archive:
        for name in TASKS:
            for f in range(5):
                scores = archive[f"{name}_{f}_inner"]
                yield name, f, h.select(scores), archive[f"{name}_{f}_logits"]


def analyze(archive, tasks):
    rows, folds, repeats, slices, by_seed = [], [], [], [], []
    if set(archive) != set(TASKS):
        raise ValueError("Task set does not match 028")
    for i, name in enumerate(TASKS):
        _, y = load_task(name)
        panel = archive[name]
        old = np.full((len(h.METHODS), len(y)), np.nan)
        for task in tasks[5*i:5*i+5]:
            _, f, selected, original = task
            _, test, _ = h.split_info(name, y, f)
            old[:, test] = original
            p, k = selected[J]
            columns, _, _ = decompose(y[test], original, panel[:, test])
            folds.append(dict(task=name, fold=f, n=len(test), shuffle_profile=p,
                              shuffle_rounds=int(h.PREFIX[k]), **average(columns)))
        columns, a, d = decompose(y, old, panel)
        observed = columns["observed"]
        best = observed.min()
        rows.append(dict(task=name, n=len(y), **average(columns),
                         best_row_delta=best, remove_best_row=(observed.sum()-best)/(len(y)-1)))
        aa, dd = a.mean(axis=1), d.mean(axis=1)
        by_seed.append(np.stack([aa, dd]))
        for r, (s, l) in enumerate(zip(aa, dd)):
            repeats.append(dict(task=name, repeat=r, shuffle=s, lightgbm=l, delta=s-l))
        if name == "diabetes":
            # Use observed-class probability of the archived LightGBM as a reference.
            prob = np.exp(-columns["L"])
            for lo, hi in ((0., .1), (.1, .5), (.5, .9), (.9, 1.01)):
                mask = (prob >= lo) & (prob < hi)
                slices.append(dict(low=lo, high=hi, n=int(mask.sum()),
                                   observed_contribution=observed[mask].sum()/len(y),
                                   fresh_contribution=columns["fresh"][mask].sum()/len(y),
                                   shuffle_loss=columns["S"][mask].sum()/len(y),
                                   lgb_loss=columns["L"][mask].sum()/len(y)))
    summary = describe(rows, np.array(by_seed))
    summary.update(fits=sum(cost(t[2]) for t in tasks), repeats=REPS)
    return {"tasks.csv": csv_bytes(rows), "folds.csv": csv_bytes(folds),
            "repeats.csv": csv_bytes(repeats), "diabetes.csv": csv_bytes(slices),
            "summary.json": h.encode(summary)}


def snapshot():
    return {**h.inputs(),
            **{p: digest(p) for p in ("src/boostpaths/shuffle_draws.py", "research/protocols/029.md",
                                      "results/028/manifest.json")}}


def retrain(tasks, jobs):
    panels = {name: np.full((2*REPS+2, len(load_task(name)[1])), np.nan) for name in TASKS}
    with ProcessPoolExecutor(jobs) as pool:
        for (name, f, _, _), prediction in zip(tasks, pool.map(fit_block, tasks), strict=True):
            _, y = load_task(name)
            _, te, _ = h.split_info(name, y, f)
            panels[name][:, te] = prediction
    return panels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("--out", type=Path, default=Path("results/029"))
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    h.verify(ORIGIN)
    tasks = list(work())
    folder = args.out
    path = folder/"logits.npz"
    manifest = folder/"manifest.json"
    initial = snapshot()
    if args.action == "run":
        folder.mkdir(exist_ok=True, parents=True)
        if any(folder.iterdir()):
            raise FileExistsError("Use a new folder for the repeat")
        values = retrain(tasks, args.jobs)
        derived = analyze(values, tasks)
        if initial != snapshot():
            raise ValueError("Inputs changed during computation")
        np.savez_compressed(path, **values)
        for key, raw in derived.items():
            (folder/key).write_bytes(raw)
        hashes = {k: sha256((folder/k).read_bytes()).hexdigest() for k in (*derived, path.name)}
        manifest.write_bytes(h.encode(dict(inputs=initial, files=hashes, repeats=REPS)))
    info = json.loads(manifest.read_bytes())
    if initial != info["inputs"]:
        raise ValueError("Input mismatch")
    with np.load(path, allow_pickle=False) as archive:
        tables = analyze(archive, tasks)
        if args.refit:
            for name, logits in retrain(tasks, args.jobs).items():
                np.testing.assert_array_equal(logits, archive[name])
    if (any((folder/k).read_bytes() != v for k, v in tables.items())
            or {k: sha256((folder/k).read_bytes()).hexdigest()
                for k in (*tables, path.name)} != info["files"]):
        raise ValueError("Comparison or checksum mismatch")
    report = json.loads(tables["summary.json"])
    print("029", report["fits"], "fits, new mean", report["primary"])


if __name__ == "__main__":
    main()
