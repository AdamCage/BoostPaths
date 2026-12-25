"""030. Re-tune shuffle with fixed folds, then repeat nested CV for all methods."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from . import holdout as h


ORIGINAL = Path("results/028")
REPEATS = {"same": 4, "fresh": 3}
SHUFFLE = h.METHODS.index("shuffle")
CONTROLS = ("lightgbm", "zero", "standard", "history")


def plan(mode, rep, name, fold, y):
    """Keep inner split and training seeds separate in the same-fold experiment."""
    if rep not in range(REPEATS[mode]) or fold not in range(5):
        raise ValueError("Invalid repeat or fold")
    offset = 100_000 * rep + 1000 * h.TASKS.index(name)
    if mode == "same":
        train, test, inner = h.split_info(name, y, fold)
        seed = 30_000_000 + offset + 100 * (fold + 1)
    else:
        outer = 31_000_000 + offset
        train, test = h.folds(y, 5, outer)[fold]
        inner = seed = outer + 100 * (fold + 1)
    return train, test, inner, seed


def retune(X, y, inner, seed, common):
    """Only nonzero penalties depend on permutations. Reuse 028's eight null profiles."""
    scores = np.zeros((h.N_PROFILES, len(h.PREFIX)))
    for j, (train, val) in enumerate(h.folds(y, 3, inner)):
        A, target, V = X[train], y[train], X[val]
        for p in range(h.N_PROFILES):
            if p % 3:
                model = h.fit("shuffle", p, A, target, seed+j+1, 128)
                logits = h.prefixes("shuffle", model, V)
                scores[p] += h.loss(logits, y[val, None]).sum(axis=0)
    scores /= len(y)
    scores[::3] = common
    return scores


def choose_shuffle(scores):
    if (scores.shape != (24, 16) or not np.isfinite(scores).all() or np.any(scores < 0)):
        raise ValueError("Invalid inner losses")
    return divmod(int(scores.argmin()), len(h.PREFIX))


def refit_shuffle(X, y, V, seed, choice):
    p, t = choice
    model = h.fit("shuffle", p, X, y, seed + 4, int(h.PREFIX[t]))
    return model.margin(V)


def train_fold(job):
    mode, rep, name, fold, common = job
    X, y = h.load_task(name)
    train, test, inner, seed = plan(mode, rep, name, fold, y)
    A, target = X[train], y[train]
    if mode == "same":
        scores = retune(A, target, inner, seed, common)
        choice = choose_shuffle(scores)
        logits = refit_shuffle(A, target, X[test], seed, choice)
    else:
        scores = h.tune(A, target, inner)
        chosen = h.select(scores)
        logits = h.refit(A, target, X[test], seed, chosen)
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite predictions")
    return scores, logits


def contrast(values, indices):
    """One equally weighted difference per task after averaging paired repeats."""
    if values.ndim != 2 or values.shape[1] != len(h.TASKS) or not np.isfinite(values).all():
        raise ValueError("Expected complete repeat by task matrix")
    d = values.mean(axis=0)
    low, high = np.quantile(d[indices].mean(axis=1), [.025, .975])
    by_name = dict(zip(h.TASKS, d, strict=True))
    loo = {name: (d.sum()-v)/(len(d)-1) for name, v in by_name.items()}
    return dict(mean=d.mean(), low=low, high=high, by_repeat=values.mean(axis=1).tolist(),
                wins=int(sum(d < 0)), ties=int(sum(d == 0)), losses=int(sum(d > 0)),
                diabetes=by_name["diabetes"], without_diabetes=loo["diabetes"],
                without_clinical=np.mean([v for n, v in by_name.items() if n not in h.CLINICAL]),
                observed=np.mean([v for n, v in by_name.items() if n not in ("magic", "tictactoe")]),
                leave_one_out=loo)


def summarize(rows, choices):
    indices = np.random.default_rng(30001).integers(len(h.TASKS), size=(20_000, len(h.TASKS)))
    results, tasks = {}, []
    for mode, count in REPEATS.items():
        records = [r for r in rows if r["mode"] == mode]
        if [(r["repeat"], r["task"]) for r in records] != [
                (r, name) for r in range(count) for name in h.TASKS]:
            raise ValueError("Incomplete task roster")
        values = {m: np.array([r[m] for r in records]).reshape(count, -1) for m in h.METHODS}
        for i, name in enumerate(h.TASKS):
            tasks.append(dict(mode=mode, task=name, **{m: v[:, i].mean() for m, v in values.items()},
                              **{"d_"+m: (values["shuffle"]-values[m])[:, i].mean()
                                 for m in CONTROLS}))
        delta = {m: contrast(values["shuffle"]-values[m], indices) for m in CONTROLS}
        picks = [r for r in choices if r["mode"] == mode and r["method"] == "shuffle"]
        counts = dict(n=len(picks), null=sum(r["profile"] % 3 == 0 for r in picks))
        if mode == "same":
            counts.update(profile_changed=sum(r["profile"] != r["old_profile"] for r in picks),
                          rounds_changed=sum(r["rounds"] != r["old_rounds"] for r in picks),
                          any_changed=sum((r["profile"], r["rounds"]) !=
                                          (r["old_profile"], r["old_rounds"]) for r in picks))
            old = np.array([r["old_shuffle"] for r in records]).reshape(count, -1)
            delta["original_shuffle"] = contrast(values["shuffle"]-old, indices)
        results[mode] = dict(repeats=count, contrasts=delta, selection=counts,
                             means={m: v.mean() for m, v in values.items()})
    return tasks, dict(primary=results["fresh"]["contrasts"]["lightgbm"], modes=results)


def analyze(panel, original, check_refits=False):
    expected = {f"{mode}_{r}_{name}_{f}_{part}" for mode, count in REPEATS.items()
                for r in range(count) for name in h.TASKS for f in range(5)
                for part in ("inner", "logits")}
    if set(panel) != expected:
        raise ValueError("Incomplete or unexpected panel")
    rows, choices = [], []
    for mode, count in REPEATS.items():
        for r in range(count):
            for name in h.TASKS:
                X, y = h.load_task(name)
                preds = np.full((len(h.METHODS), len(y)), np.nan)
                old = np.full(len(y), np.nan)
                for f in range(5):
                    train, test, inner, seed = plan(mode, r, name, f, y)
                    key = f"{mode}_{r}_{name}_{f}"
                    scores, logits = panel[key+"_inner"], panel[key+"_logits"]
                    if np.isfinite(preds[:, test]).any():
                        raise ValueError("Overlapping folds")
                    old_p = old_t = None
                    if mode == "same":
                        before = original[f"{name}_{f}_inner"][SHUFFLE]
                        old_p, old_t = choose_shuffle(before)
                        chosen = [choose_shuffle(scores)]
                        np.testing.assert_array_equal(scores[::3], before[::3])
                        if logits.shape != (len(test),):
                            raise ValueError("Wrong number of held-out predictions")
                        saved = original[f"{name}_{f}_logits"]
                        old[test] = saved[SHUFFLE]
                        preds[:, test] = saved
                        preds[SHUFFLE, test] = logits
                        methods = ("shuffle",)
                        if check_refits:
                            check = refit_shuffle(X[train], y[train], X[test], seed, chosen[0])
                            np.testing.assert_allclose(check, logits, rtol=0, atol=1e-10)
                        scores, logits = scores[None], logits[None]
                    else:
                        chosen = h.select(scores)
                        methods = h.METHODS
                        if logits.shape != (len(methods), len(test)):
                            raise ValueError("Wrong held-out matrix shape")
                        preds[:, test] = logits
                        if check_refits:
                            check = h.refit(X[train], y[train], X[test], seed, chosen)
                            np.testing.assert_allclose(check, logits, rtol=0, atol=1e-10)
                    if check_refits and f == 0 and name in (h.TASKS[0], "diabetes"):
                        replay = (retune(X[train], y[train], inner, seed, before[::3])[None]
                                  if mode == "same" else h.tune(X[train], y[train], inner))
                        np.testing.assert_allclose(scores, replay, atol=1e-12, rtol=0)
                    for j, (p, t) in enumerate(chosen):
                        choices.append(dict(mode=mode, repeat=r, task=name, fold=f,
                                            method=methods[j], inner_seed=inner, fit_seed=seed+4,
                                            profile=p, rounds=int(h.PREFIX[t]), inner=scores[j, p, t],
                                            test=h.loss(logits[j], y[test]).mean(), n=len(test),
                                            old_profile=old_p,
                                            old_rounds=None if old_t is None else int(h.PREFIX[old_t])))
                if not np.isfinite(preds).all():
                    raise ValueError("Invalid or missing predictions")
                rows.append(dict(mode=mode, repeat=r, task=name, n=len(y),
                                 **dict(zip(h.METHODS, h.loss(preds, y).mean(axis=1), strict=True)),
                                 old_shuffle=h.loss(old, y).mean() if mode == "same" else None))
    tasks, summary = summarize(rows, choices)
    return {"runs.csv": h.csv_bytes(rows), "choices.csv": h.csv_bytes(choices),
            "tasks.csv": h.csv_bytes(tasks), "summary.json": h.encode(summary)}


def inputs():
    extra = ("research/protocols/030.md", "src/boostpaths/shuffle_repeats.py")
    return {**h.inputs(), **{f: h.digest(f) for f in extra},
            **{p.as_posix(): sha256(p.read_bytes()).hexdigest()
               for p in (ORIGINAL/"panel.npz", ORIGINAL/"manifest.json")}}


def run(folder, jobs):
    folder.mkdir(exist_ok=True, parents=True)
    if any(folder.iterdir()):
        raise FileExistsError("Output directory must be empty")
    snapshot = inputs()
    sizes = {name: h.load_task(name)[0].size for name in h.TASKS}
    panel = {}
    with np.load(ORIGINAL/"panel.npz", allow_pickle=False) as archive:
        original = dict(archive)
    start = perf_counter()
    with ProcessPoolExecutor(jobs) as pool:
        for mode, count in REPEATS.items():
            tasks = [(mode, r, name, f, original[f"{name}_{f}_inner"][SHUFFLE, ::3]
                      if mode == "same" else None)
                     for name in sorted(h.TASKS, key=sizes.get, reverse=True)
                     for r in range(count) for f in range(5)]
            for i, (task, result) in enumerate(zip(tasks, pool.map(train_fold, tasks), strict=True), 1):
                key = "_".join(map(str, task[:4]))
                panel[key+"_inner"], panel[key+"_logits"] = result
                if i % 25 == 0 or i == len(tasks):
                    print(mode, i, "of", len(tasks), round(perf_counter()-start, 1), "s", flush=True)
    duration = perf_counter()-start
    if snapshot != inputs():
        raise ValueError("Inputs changed during fitting")
    np.savez_compressed(folder/"panel.npz", **panel)
    derived = analyze(panel, original)
    for file, data in derived.items():
        (folder/file).write_bytes(data)
    info = dict(inputs=snapshot, methods=h.METHODS, repeats=REPEATS,
                packages={p: version(p) for p in ("numba", "numpy", "lightgbm", "scikit-learn", "scipy")},
                python=platform.python_version(), jobs=jobs, wall_seconds=duration,
                inner_fits=110*3*(16*REPEATS["same"]+96*REPEATS["fresh"]),
                outer_fits=110*(REPEATS["same"]+5*REPEATS["fresh"]),
                files={f: sha256((folder/f).read_bytes()).hexdigest() for f in ["panel.npz", *derived]})
    (folder/"manifest.json").write_bytes(h.encode(info))


def verify(folder, check_refits):
    meta = json.loads((folder/"manifest.json").read_bytes())
    if (meta["inputs"] != inputs() or meta["methods"] != list(h.METHODS)
            or meta["repeats"] != REPEATS
            or set(meta["files"]) != {"panel.npz", "runs.csv", "choices.csv", "tasks.csv", "summary.json"}
            or any(sha256((folder/f).read_bytes()).hexdigest() != v for f, v in meta["files"].items())):
        raise ValueError("Manifest mismatch")
    with (np.load(folder/"panel.npz", allow_pickle=False) as panel,
          np.load(ORIGINAL/"panel.npz", allow_pickle=False) as archive):
        derived = analyze(panel, dict(archive), check_refits)
    if any((folder/f).read_bytes() != data for f, data in derived.items()):
        raise ValueError("Replay mismatch")
    print(json.loads(derived["summary.json"])["primary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("--out", type=Path, default=Path("results/030"))
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--check-refits", action="store_true")
    args = parser.parse_args()
    h.verify(ORIGINAL)
    if args.action == "run":
        run(args.out, args.jobs)
    verify(args.out, args.check_refits)
