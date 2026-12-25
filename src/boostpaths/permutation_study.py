"""034. Vary the variance of the actual shuffle penalty on the two UCI panels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from . import holdout_data, permutation_average as pa, random_holdout as rh
from . import random_priority as rp, shuffle_draws as sd
from .selection import csv_bytes, digest

ARMS = ("one", "avg16", "avg64", "mean", "zero")
REPS = 8
TASKS = {"S": sd.TASKS, "Z": sd.TASKS, "F": rh.TASKS}
ZERO = sd.h.METHODS.index("zero")
REF = Path("results")
old_data = lru_cache(maxsize=3)(sd.load_task)


def designs():
    for name, f, choices, _ in sd.work():
        for group, m in (("S", sd.J), ("Z", ZERO)):
            p, t = choices[m]
            yield group, name, f, int(p), int(sd.h.PREFIX[t])
    for name in rh.TASKS:
        for f in range(5):
            yield "F", name, f, None, 64


def settings(p, rounds):
    if p is None:
        return dict(rounds=rounds, leaves=8, min_rows=8, eta=.1, l2=3., lam=.5)
    base, option = divmod(p, 3)
    eta, (leaves, minimum), l2 = sd.h.BASE[base]
    return dict(rounds=rounds, leaves=leaves, min_rows=minimum, eta=eta, l2=l2,
                lam=(0., .5, 1.)[option])


def block(job):
    group, name, f, p, rounds = job
    if group == "F":
        X, y = rh.read_task(name)
        train, test, b = rh.spec(name, y, f)
        seeds = range(b+100, b+100+REPS)
    else:
        X, y = old_data(name)
        train, test, _ = sd.h.split_info(name, y, f)
        seeds = sd.fresh_seeds(sd.TASKS.index(name), f, "shuffle")[:REPS]
    args = settings(p, rounds)
    A, u, V = X[train], y[train], X[test]
    z = np.empty((len(ARMS), REPS, len(test)))
    if args["lam"] == 0:
        z[:] = pa.fit(A, u, seed=seeds[0], **args).margin(V)
    else:
        for i, d in enumerate((1, 16, 64)):
            for r, seed in enumerate(seeds):
                z[i, r] = pa.fit(A, u, draws=d, seed=seed, **args).margin(V)
        for i, mode in enumerate(ARMS[3:], 3):
            z[i] = rp.fit(A, u, mode=mode, **args).margin(V)
    return test, z


def rebuild(jobs, reference=None):
    panel = {}
    tasks = list(designs())
    start = perf_counter()
    with ProcessPoolExecutor(jobs) as pool:
        for i, (job, (test, z)) in enumerate(zip(tasks, pool.map(block, tasks), strict=True), 1):
            group, name = job[:2]
            key = f"{group}_{name}"
            if key not in panel:
                _, y = (rh.read_task if group == "F" else old_data)(name)
                panel[key] = np.full((len(ARMS), REPS, len(y)), np.nan)
            if np.isfinite(panel[key][:, :, test]).any():
                raise ValueError(f"{key}: overlapping test sets")
            panel[key][:, :, test] = z
            if i % 40 == 0:
                print(i, "blocks", round(perf_counter()-start, 1), "seconds", flush=True)
    if reference is not None:
        for k, v in panel.items():
            np.testing.assert_array_equal(v, reference[k])
    return panel


def check_references(panel):
    def equal(a, b):
        np.testing.assert_allclose(a, b, atol=1e-14, rtol=0.)

    with (np.load(REF/"029/logits.npz") as draws, np.load(REF/"029/crossed.npz") as swap,
          np.load(REF/"028/panel.npz") as original, np.load(REF/"033/panel.npz") as new):
        for name in sd.TASKS:
            S, Z = panel["S_"+name], panel["Z_"+name]
            saved = draws[name]
            equal(S[0], saved[:REPS])
            equal(S[-1, 0], saved[-2])
            equal(Z[0], swap[name][:REPS])
            _, y = old_data(name)
            for f in range(5):
                _, test, _ = sd.h.split_info(name, y, f)
                equal(Z[-1, 0, test], original[f"{name}_{f}_logits"][ZERO])
        for name in rh.TASKS:
            F = panel["F_"+name]
            _, y = rh.read_task(name)
            for f in range(5):
                _, test, _ = rh.spec(name, y, f)
                fixed = new[f"{name}_{f}_fixed"]
                equal(F[0][:, test], fixed[:, rh.FIXED.index("shuffle")])
                equal(F[-1][:, test], fixed[:, rh.FIXED.index("zero")])


def paired(d, names, idx, *, primary=False):
    q = .0125 if primary else .025
    lo, hi = np.quantile(d[idx].mean(axis=1), [q, 1-q])
    loo = {name: (d.sum()-a)/(len(d)-1) for name, a in zip(names, d, strict=True)}
    return dict(mean=d.mean(), low=lo, high=hi, level=1-2*q, loo=loo,
                wins=int(sum(d < -1e-14)), ties=int(sum(abs(d) <= 1e-14)),
                losses=int(sum(d > 1e-14)))


def summarize(scores, names, seed, *, primary_level=True):
    # Axes are task, method, start. Resampling reuses the same task indices.
    idx = np.random.default_rng(seed).integers(len(names), size=(40000, len(names)))
    data = scores.mean(axis=2)
    per_task = dict(zip(ARMS, data.T, strict=True))
    primary = paired(data[:, 0]-data[:, 2], names, idx, primary=primary_level)
    secondary = {}
    for i, a in enumerate(ARMS):
        for b in ARMS[i+1:]:
            if (a, b) != ("one", "avg64"):
                secondary[a+"_minus_"+b] = paired(per_task[a]-per_task[b], names, idx)
    return dict(means={k: v.mean() for k, v in per_task.items()},
                primary=primary, secondary=secondary,
                by_seed=(scores[:, 0]-scores[:, 2]).mean(axis=0).tolist())


def analyze(panel):
    if set(panel) != {g+"_"+name for g, names in TASKS.items() for name in names}:
        raise ValueError("Unexpected panel composition")
    check_references(panel)
    stats, rows, repeats = {}, [], []
    for group, names in TASKS.items():
        losses = []
        for name in names:
            z = panel[group+"_"+name]
            _, y = (rh.read_task if group == "F" else old_data)(name)
            if z.shape != (5, REPS, len(y)) or not np.isfinite(z).all():
                raise ValueError("Invalid logit array")
            if np.any(z[3:] != z[3:, :1]):
                raise ValueError("Deterministic arm changed")
            loss = sd.losses(z, y).mean(axis=-1)
            losses.append(loss)
            for r, values in enumerate(loss.T):
                repeats.append(dict(group=group, task=name, repeat=r, **dict(zip(ARMS, values))))
        stats[group] = np.array(losses)
    stats["SZ"] = .5 * (stats["S"] + stats["Z"])
    for group, results in stats.items():
        names = TASKS["F" if group == "F" else "S"]
        for name, v in zip(names, results.mean(axis=-1), strict=True):
            rows.append(dict(group=group, task=name, **dict(zip(ARMS, v)),
                             randomness=v[0]-v[2], rectification_and_residual=v[2]-v[3],
                             shift=v[3]-v[4], total=v[0]-v[4]))
    summary = dict(old=summarize(stats["SZ"], sd.TASKS, 34001),
                   new=summarize(stats["F"], rh.TASKS, 34002))
    for g in ("S", "Z"):
        summary[g] = summarize(stats[g], sd.TASKS, 34001, primary_level=False)
    return {"tasks.csv": csv_bytes(rows), "repeats.csv": csv_bytes(repeats),
            "summary.json": sd.h.encode(summary)}


def file_hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def snapshot():
    sources = ["research/protocols/034.md", "research/protocols/033.md", "research/protocols/029.md",
               "research/protocols/028.md", "env/regularization/uv.lock"]
    sources += ["src/boostpaths/"+m+".py" for m in (
        "priority", "random_priority", "permutation_average", "permutation_study", "holdout_data",
        "holdout", "shuffle_draws", "random_sources", "random_holdout", "selection", "trajectory")]
    archives = ("028/panel", "029/logits", "029/crossed", "033/panel")
    return {**{k: digest(k) for k in sources},
            **{f"results/{a}.npz": file_hash(REF/(a+".npz")) for a in archives}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("--out", type=Path, default=REF/"034")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    folder = args.out
    holdout_data._verify_panel()
    print("New panel SHA-256", rh.sources.verify_panel(), flush=True)
    inputs = snapshot()
    if args.action == "run":
        folder.mkdir(exist_ok=True, parents=True)
        if any(folder.iterdir()):
            raise FileExistsError("Use an empty output directory")
        start = perf_counter()
        data = rebuild(args.jobs)
        elapsed = perf_counter()-start
        derived = analyze(data)
        if inputs != snapshot():
            raise ValueError("Inputs changed during fitting")
        np.savez_compressed(folder/"panel.npz", **data)
        for k, v in derived.items():
            (folder/k).write_bytes(v)
        active = sum(settings(p, t)["lam"] > 0 for _, _, _, p, t in designs())
        total = sum(5*len(names) for names in TASKS.values())
        manifest = dict(inputs=inputs, arms=ARMS, repetitions=REPS, jobs=args.jobs,
                        blocks=total, active_blocks=active, fits=total+active*(3*REPS+1),
                        wall_seconds=elapsed, python=platform.python_version(),
                        packages={p: version(p) for p in ("numba", "numpy", "scipy", "scikit-learn")},
                        files={k: file_hash(folder/k) for k in ("panel.npz", *derived)})
        (folder/"manifest.json").write_bytes(sd.h.encode(manifest))

    info = json.loads((folder/"manifest.json").read_bytes())
    if (info["inputs"] != inputs or info["arms"] != list(ARMS)
            or info["repetitions"] != REPS):
        raise ValueError("Manifest mismatch")
    with np.load(folder/"panel.npz", allow_pickle=False) as archive:
        derived = analyze(archive)
        if args.refit:
            rebuild(args.jobs, reference=archive)
    if (any((folder/k).read_bytes() != v for k, v in derived.items())
            or {k: file_hash(folder/k) for k in ("panel.npz", *derived)} != info["files"]):
        raise ValueError("Results mismatch")
    print(info["fits"], "verified fits in archive")
    for group, result in json.loads(derived["summary.json"]).items():
        s = result["primary"]
        print(group, s["mean"], s["low"], s["high"])


if __name__ == "__main__":
    main()
