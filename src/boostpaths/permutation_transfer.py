"""035. Cross the selected and fixed profiles with both UCI task panels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from . import permutation_study as ps
from .permutation_study import sd, rh, pa, REPS, REF, file_hash
from .selection import csv_bytes, digest


def designs():
    for name in sd.TASKS:
        for f in range(5):
            yield "old", name, f, {"F": (None, 64)}
    with np.load(REF/"033/panel.npz", allow_pickle=False) as base:
        for name in rh.TASKS:
            for f in range(5):
                chosen = rh.select(base[f"{name}_{f}_inner"])
                profiles = {}
                for label, method in (("S", "shuffle"), ("Z", "zero")):
                    for r, (p, t) in enumerate(chosen[:, rh.TUNED.index(method)]):
                        profiles[label+str(r)] = (int(p), int(sd.h.PREFIX[t]))
                yield "new", name, f, profiles


def fit_block(job):
    panel, name, f, profiles = job
    if panel == "old":
        X, y = ps.old_data(name)
        tr, te, _ = sd.h.split_info(name, y, f)
        seeds = sd.fresh_seeds(sd.TASKS.index(name), f, "shuffle")[:REPS]
    else:
        X, y = rh.read_task(name)
        tr, te, b = rh.spec(name, y, f)
        seeds = range(b+100, b+100+REPS)
    A, u, V = X[tr], y[tr], X[te]
    cache = {}
    for key in dict.fromkeys(profiles.values()):
        params = ps.settings(*key)
        z = np.empty((2, REPS, len(te)))
        if not params["lam"]:
            z[:] = pa.fit(A, u, seed=seeds[0], **params).margin(V)
        else:
            for i, d in enumerate((1, 64)):
                for r, seed in enumerate(seeds):
                    z[i, r] = pa.fit(A, u, seed=seed, draws=d, **params).margin(V)
        cache[key] = z
    return te, {label: cache[k] for label, k in profiles.items()}


def build(jobs, reference=None):
    arrays = {}
    work = list(designs())
    start = perf_counter()
    with ProcessPoolExecutor(jobs) as pool:
        for i, (job, (test, blocks)) in enumerate(zip(work, pool.map(fit_block, work), strict=True), 1):
            panel, name, f, _ = job
            _, y = (ps.old_data if panel == "old" else rh.read_task)(name)
            for label, z in blocks.items():
                key = label+"_"+name
                if key not in arrays:
                    arrays[key] = np.full((2, REPS, len(y)), np.nan)
                if np.isfinite(arrays[key][:, :, test]).any():
                    raise ValueError(f"{key} repeated test rows at {f}")
                arrays[key][:, :, test] = z
            if i % 35 == 0:
                print(i, "blocks", round(perf_counter()-start, 1), "seconds", flush=True)
    if reference is not None:
        for k, v in arrays.items():
            np.testing.assert_array_equal(v, reference[k])
    return arrays


def evaluate(tuned, fixed, names, seed):
    # Score the two algorithms before taking differences. Pair at the task level.
    t, f = (a[:, 0]-a[:, 1] for a in (tuned, fixed))
    idx = np.random.default_rng(seed).integers(len(names), size=(40000, len(names)))
    out = {}
    for k, d in (("tuned", t), ("fixed", f), ("change", t-f)):
        out[k] = ps.paired(d.mean(axis=1), names, idx, primary=k != "change")
        out[k]["by_seed"] = d.mean(axis=0).tolist()
    for k, arr in (("tuned", tuned), ("fixed", fixed)):
        out[k].update(one=arr[:, 0].mean(), avg64=arr[:, 1].mean())
    return out, idx


def analyze(archive):
    expected = {g+"_"+name for _, name, _, choices in designs() for g in choices}
    if set(archive) != expected:
        raise ValueError("Missing or unexpected logit arrays")
    rows, repeats, summary = [], [], {}
    with np.load(REF/"034/panel.npz", allow_pickle=False) as previous:
        for panel, names, seed in (("old", sd.TASKS, 35001), ("new", rh.TASKS, 35002)):
            old = panel == "old"
            labels = ("S", "Z") if old else ("S0", "S1", "S2", "Z0", "Z1", "Z2")
            raw = {g: [] for g in ("F", *labels)}
            for name in names:
                _, y = (ps.old_data if old else rh.read_task)(name)
                for label in raw:
                    key = f"{label}_{name}"
                    z = archive[key] if key in expected else previous[key][[0, 2]]
                    if z.shape != (2, REPS, len(y)) or not np.isfinite(z).all():
                        raise ValueError(f"Invalid logits for {key}")
                    cost = sd.losses(z, y).mean(axis=-1)
                    raw[label].append(cost)
                    for r, (one, avg64) in enumerate(cost.T):
                        repeats.append(dict(panel=panel, task=name, profile=label, repeat=r,
                                            one=one, avg64=avg64, difference=one-avg64))
            fixed = np.stack(raw["F"])
            tuned = np.mean([raw[g] for g in labels], axis=0)
            report, idx = evaluate(tuned, fixed, names, seed)
            for k, groups in (("S", labels[:len(labels)//2]), ("Z", labels[len(labels)//2:]),
                              ("first", (labels[0], labels[len(labels)//2]))):
                values = np.mean([raw[g] for g in groups], axis=0)
                d = (values[:, 0]-values[:, 1]).mean(axis=1)
                report[k] = ps.paired(d, names, idx)
            summary[panel] = report
            for name, a, b in zip(names, tuned.mean(axis=2), fixed.mean(axis=2), strict=True):
                dt, df = a[0]-a[1], b[0]-b[1]
                rows.append(dict(panel=panel, task=name, tuned_one=a[0], tuned_avg64=a[1],
                                 fixed_one=b[0], fixed_avg64=b[1], tuned=dt, fixed=df, change=dt-df))
    profiles = []
    with np.load(REF/"033/panel.npz", allow_pickle=False) as original:
        for panel, name, f, choices in designs():
            for g, (p, t) in choices.items():
                lam = ps.settings(p, t)["lam"]
                profiles.append(dict(panel=panel, task=name, fold=f, group=g, profile=p,
                                     trees=t, strength=lam))
                if lam == 0.:
                    _, y = rh.read_task(name)
                    _, test, _ = rh.spec(name, y, f)
                    m = rh.TUNED.index("shuffle" if g[0] == "S" else "zero")
                    ref = original[f"{name}_{f}_tuned"][int(g[1]), m]
                    z = archive[f"{g}_{name}"][:, :, test]
                    np.testing.assert_allclose(z, np.broadcast_to(ref, z.shape), atol=1e-14, rtol=0.)
    return {"summary.json": sd.h.encode(summary), "tasks.csv": csv_bytes(rows),
            "repeats.csv": csv_bytes(repeats), "profiles.csv": csv_bytes(profiles)}


def snapshot():
    return {**ps.snapshot(), "results/034/panel.npz": file_hash(REF/"034/panel.npz"),
            "research/protocols/035.md": digest("research/protocols/035.md"),
            "src/boostpaths/permutation_transfer.py": digest(__file__)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("--out", type=Path, default=REF/"035")
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    folder = args.out
    ps.holdout_data._verify_panel()
    print("New panel SHA-256", rh.sources.verify_panel(), flush=True)
    inputs = snapshot()
    if args.action == "run":
        folder.mkdir(exist_ok=True, parents=True)
        if any(folder.iterdir()):
            raise FileExistsError("Use an empty output directory")
        start = perf_counter()
        data = build(args.jobs)
        elapsed = perf_counter()-start
        outputs = analyze(data)
        if inputs != snapshot():
            raise ValueError("Inputs changed during fitting")
        np.savez_compressed(folder/"panel.npz", **data)
        for k, v in outputs.items():
            (folder/k).write_bytes(v)
        cost = sum(2*REPS if ps.settings(*key)["lam"] else 1
                   for *_, choices in designs() for key in set(choices.values()))
        info = dict(inputs=inputs, arms=["one", "avg64"], repetitions=REPS, wall_seconds=elapsed,
                    jobs=args.jobs, fits=cost, python=platform.python_version(),
                    packages={p: version(p) for p in ("numba", "numpy", "scipy", "scikit-learn")},
                    files={k: file_hash(folder/k) for k in ("panel.npz", *outputs)})
        (folder/"manifest.json").write_bytes(sd.h.encode(info))
    info = json.loads((folder/"manifest.json").read_bytes())
    if (info["inputs"] != inputs or info["arms"] != ["one", "avg64"]
            or info["repetitions"] != REPS):
        raise ValueError("Manifest mismatch")
    with np.load(folder/"panel.npz", allow_pickle=False) as archive:
        outputs = analyze(archive)
        if args.refit:
            build(args.jobs, reference=archive)
    if (any((folder/k).read_bytes() != v for k, v in outputs.items())
            or {k: file_hash(folder/k) for k in ("panel.npz", *outputs)} != info["files"]):
        raise ValueError("Results mismatch")
    print(info["fits"], "verified fits in archive")
    for group, result in json.loads(outputs["summary.json"]).items():
        for key in ("tuned", "fixed", "change"):
            s = result[key]
            print(group, key, s["mean"], s["low"], s["high"])


if __name__ == "__main__":
    main()
