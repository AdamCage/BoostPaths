"""033. Prespecified independent task-level tests for random split priorities."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
from itertools import product
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from . import holdout as h, random_priority as rp, random_sources as sources
from .selection import csv_bytes, digest

TUNED = ("shuffle", "lightgbm", "standard", "zero", "gaussian", "moment")
FIXED = ("gaussian", "expected", "zero", "standard", "shuffle", "moment")
AUDIT = ("shuffle", "gaussian", "moment", "zero")
N_TRIES, N_FIXED = 3, 8
K = .5
TASKS = sources.TASKS
KEYS = ("inner", "tuned", "fixed", "events")
read_task = lru_cache(maxsize=3)(sources.load_task)


def spec(name, y, f):
    s = 33_000_000 + TASKS.index(name)*10_000
    train, test = h.folds(y, 5, s)[f]
    return train, test, s + 1000*(f+1)


def candidate(method, profile, X, y, seed, length):
    if method in h.METHODS:
        return h.fit(method, profile, X, y, seed, length)
    base, option = divmod(profile, 3)
    eta, (leaves, minimum), l2 = h.BASE[base]
    return rp.fit(X, y, mode=method, lam=(0., .5, 1.)[option], eta=eta, l2=l2,
                  min_rows=minimum, leaves=leaves, rounds=length, k=K, seed=seed)


def cache_key(method, p, r):
    # Every custom zero-charge candidate coincides with ordinary zero-cutoff growth.
    if method != "lightgbm" and p % 3 == 0:
        return ("standard", p, 0)
    if method in ("standard", "zero"):
        return (method, p, 0)
    return method, p, r


def tune(X, y, b):
    """No outer observations enter the inner loop. Retain all scores, including ties."""
    scores = np.zeros((N_TRIES, len(TUNED), h.N_PROFILES, len(h.PREFIX)))
    for j, (train, val) in enumerate(h.folds(y, 3, b)):
        A, u, V = X[train], y[train], X[val]
        cache = {}
        for r, m, p in np.ndindex(scores.shape[:-1]):
            method = TUNED[m]
            key = cache_key(method, p, r)
            if key not in cache:
                model = candidate(method, p, A, u, b+10*r+j+1, 128)
                z = h.prefixes(method, model, V)
                cache[key] = h.loss(z, y[val, None]).sum(axis=0)
            scores[r, m, p] += cache[key]
    return scores/len(y)


def select(scores):
    if (scores.shape != (N_TRIES, len(TUNED), 24, 16)
            or not np.isfinite(scores).all() or np.any(scores < 0)):
        raise ValueError("Invalid inner losses")
    for r, m in np.ndindex(scores.shape[:2]):
        if TUNED[m] != "lightgbm":
            np.testing.assert_array_equal(scores[r, m, ::3], scores[0, 0, ::3])
        if TUNED[m] in ("standard", "zero"):
            np.testing.assert_array_equal(scores[r, m], scores[0, m])
    best = scores.reshape(N_TRIES, len(TUNED), -1).argmin(axis=-1)
    return np.stack(divmod(best, len(h.PREFIX)), axis=-1)


def tuned_refits(A, u, V, b, chosen):
    z = np.empty((N_TRIES, len(TUNED), len(V)))
    for r, m in np.ndindex(z.shape[:2]):
        method = TUNED[m]
        p, t = map(int, chosen[r, m])
        model = candidate(method, p, A, u, b+10*r+4, int(h.PREFIX[t]))
        z[r, m] = h.engines.margin(method, model, V) if method == "lightgbm" else model.margin(V)
    return z


def fixed_refits(A, u, V, b):
    from . import expected_priority

    z = np.empty((N_FIXED, len(FIXED), len(V)))
    events = np.zeros((N_FIXED, len(AUDIT), 4), dtype=np.int64)
    for m, method in enumerate(FIXED):
        generator = expected_priority.fit if method == "expected" else rp.fit
        random = method in ("shuffle", "moment", "gaussian")
        for r in range(N_FIXED if random else 1):
            kwargs = dict(mode=method, rounds=64, leaves=8, min_rows=8, n_bins=16,
                          eta=.1, l2=3., lam=0. if method == "standard" else .5,
                          seed=b+100+r, k=K)
            z[r, m] = generator(A, u, **kwargs).margin(V)
            if method in AUDIT:
                model = rp.fit(A, u, **kwargs, audit=True)
                events[r, AUDIT.index(method)] = model.events[:, 0, :].sum(axis=0)
        if not random:
            z[1:, m] = z[0, m]
            if method in AUDIT:
                # A deterministic audit is stored once. Other slots remain empty.
                assert not events[1:, AUDIT.index(method)].any()
    return z, events


def run_fold(job):
    name, f = job
    X, y = read_task(name)
    train, test, b = spec(name, y, f)
    A, u = X[train], y[train]
    scores = tune(A, u, b)
    choice = select(scores)
    tuned = tuned_refits(A, u, X[test], b, choice)
    fixed, events = fixed_refits(A, u, X[test], b)
    return scores, tuned, fixed, events


def contrasts(values, a, b, indices, *, primary=False):
    d = values[a]-values[b]
    q = .0125 if primary else .025
    low, high = np.quantile(d[indices].mean(axis=1), [q, 1-q])
    loo = {name: (d.sum()-v)/(len(d)-1) for name, v in zip(TASKS, d, strict=True)}
    def selected(names):
        return d[[name in names for name in TASKS]].mean()

    native, observed = set(sources.NATIVE), set(TASKS)-set(sources.SYNTHETIC)
    return dict(first=a, second=b, mean=d.mean(), level=1-2*q, low=low, high=high,
                wins=int(sum(d < -1e-14)), ties=int(sum(abs(d) <= 1e-14)),
                losses=int(sum(d > 1e-14)), native=selected(native),
                observed=selected(observed), native_observed=selected(native & observed),
                loo=loo)


def summarize(rows, choices, counts):
    if [r["task"] for r in rows] != list(TASKS):
        raise ValueError("Incomplete panel")
    values = {k: np.array([r[k] for r in rows]) for k in rows[0] if k not in ("task", "n")}
    idx = np.random.default_rng(33001).integers(len(rows), size=(40000, len(rows)))
    primary = {key: contrasts(values, key+"_"+m[0], key+"_"+m[1], idx, primary=True)
               for key, m in (("tuned", TUNED), ("fixed", FIXED))}
    secondary = {}
    for key, methods in (("tuned", TUNED), ("fixed", FIXED)):
        for i, method in enumerate(methods):
            for other in methods[i+1:]:
                if (method, other) != methods[:2]:
                    label = f"{key}_{method}_minus_{other}"
                    secondary[label] = contrasts(values, key+"_"+method, key+"_"+other, idx)
    stats = {}
    for name in TUNED:
        picks = [r for r in choices if r["method"] == name]
        stats[name] = dict(count=len(picks), at_8=sum(p["trees"] == 8 for p in picks),
                           at_128=sum(p["trees"] == 128 for p in picks),
                           option_zero=sum(p["profile"] % 3 == 0 for p in picks))
    rates = {}
    for method in AUDIT:
        events = np.array([r["changed"]/r["total"] for r in counts if r["method"] == method])
        rates[method] = events.mean()
    return dict(primary=primary, secondary=secondary, profiles=stats,
                mean={k: v.mean() for k, v in values.items()}, changed=rates,
                n=sum(r["n"] for r in rows), tasks=len(TASKS))



def analyze(archive, *, refits=False):
    expected = {f"{i}_{f}_{key}" for i, f, key in product(TASKS, range(5), KEYS)}
    if set(archive) != expected:
        raise ValueError("Missing or unexpected archive elements")
    rows, repeats, choices, counts = [], [], [], []
    for name in TASKS:
        X, y = read_task(name)
        all_z = {"tuned": np.full((N_TRIES, len(TUNED), len(y)), np.nan),
                 "fixed": np.full((N_FIXED, len(FIXED), len(y)), np.nan)}
        total = np.zeros((len(AUDIT), 4), dtype=int)
        for f in range(5):
            train, test, b = spec(name, y, f)
            inner, tuned, fixed, events = (archive[f"{name}_{f}_{key}"] for key in KEYS)
            pick = select(inner)
            if refits:
                rebuilt = tuned_refits(X[train], y[train], X[test], b, pick)
                z, e = fixed_refits(X[train], y[train], X[test], b)
                for actual, ref in ((tuned, rebuilt), (fixed, z), (events, e)):
                    np.testing.assert_array_equal(actual, ref)
            if events.shape != (N_FIXED, len(AUDIT), 4) or np.any(events < 0):
                raise ValueError("Invalid event matrix")
            sizes = events.sum(axis=2)
            if (np.any(sizes[:, :3] != sizes[0, 3]) or np.any(sizes[1:, 3] != 0)
                    or sizes[0, 3] == 0):
                raise ValueError("Inconsistent states in audit")
            total += events.sum(axis=0)
            for family, logits in (("tuned", tuned), ("fixed", fixed)):
                out = all_z[family]
                if (logits.shape != out[:, :, test].shape or not np.isfinite(logits).all()
                        or np.isfinite(out[:, :, test]).any()):
                    raise ValueError("Invalid prediction array or split")
                out[:, :, test] = logits
            for r, m in np.ndindex(pick.shape[:2]):
                p, t = map(int, pick[r, m])
                choices.append(dict(task=name, fold=f, repeat=r, method=TUNED[m], profile=p,
                                    trees=int(h.PREFIX[t]), inner=inner[r, m, p, t],
                                    test=h.loss(tuned[r, m], y[test]).mean(), n=len(test)))
        row = dict(task=name, n=len(y))
        for family, methods in (("tuned", TUNED), ("fixed", FIXED)):
            if not np.isfinite(all_z[family]).all():
                raise ValueError("Not every outer row received a prediction")
            values = h.loss(all_z[family], y).mean(axis=-1)
            for r, scores in enumerate(values):
                repeats.append(dict(task=name, family=family, repeat=r,
                                    **{m: v for m, v in zip(methods, scores)}))
            for m, scores in zip(methods, values.T, strict=True):
                row[family+"_"+m] = scores.mean()
        rows.append(row)
        for m, hits in zip(AUDIT, total, strict=True):
            counts.append(dict(task=name, method=m, same=hits[0], split=hits[1], branch=hits[2],
                               stop=hits[3], changed=hits[1:].sum(), total=hits.sum()))
    # Both families have different rosters. Use a single rectangular schema.
    repeat_rows = [dict(task=r["task"], family=r["family"], repeat=r["repeat"],
                        **{m: r.get(m, "") for m in sorted(set(FIXED) | set(TUNED))}) for r in repeats]
    return {"tasks.csv": csv_bytes(rows), "choices.csv": csv_bytes(choices),
            "repeats.csv": csv_bytes(repeat_rows), "events.csv": csv_bytes(counts),
            "summary.json": h.encode(summarize(rows, choices, counts))}


def inputs():
    files = ("research/protocols/033.md", "research/protocols/032.md", "research/protocols/031.md",
             "research/protocols/028.md", "results/031/calibration.json", "research/random-sources.md",
             "env/regularization/uv.lock",
             *(f"src/boostpaths/{m}.py" for m in ("random_holdout", "random_sources", "holdout",
                                                  "priority", "random_priority", "expected_priority",
                                                  "engines", "noise", "selection", "trajectory")))
    return {f: digest(f) for f in files}


def run(folder, jobs):
    folder.mkdir(exist_ok=True, parents=True)
    if any(folder.iterdir()):
        raise FileExistsError("Use an empty output directory")
    snapshot = inputs()
    tasks = list(product(TASKS, range(5)))
    panel = {}
    start = perf_counter()
    with ProcessPoolExecutor(jobs) as pool:
        for i, ((name, f), values) in enumerate(zip(tasks, pool.map(run_fold, tasks), strict=True), 1):
            for key, value in zip(KEYS, values, strict=True):
                panel[f"{name}_{f}_{key}"] = value
            if i % 5 == 0:
                print(i, "outer folds", round(perf_counter()-start, 1), "seconds", flush=True)
    seconds = perf_counter()-start
    if inputs() != snapshot:
        raise ValueError("Inputs changed during fitting")
    derived = analyze(panel)
    np.savez_compressed(folder/"panel.npz", **panel)
    for k, v in derived.items():
        (folder/k).write_bytes(v)
    unique = {cache_key(m, p, r) for m, p, r in product(TUNED, range(24), range(N_TRIES))}
    info = dict(inputs=snapshot, panel_sha256=sources.PANEL_SHA256, jobs=jobs, wall_seconds=seconds,
                tuned=TUNED, fixed=FIXED, audit=AUDIT, inner_fits=len(unique)*3*len(tasks),
                outer_fits=len(tasks)*(N_TRIES*len(TUNED)+3*N_FIXED+3),
                audit_fits=len(tasks)*(3*N_FIXED+1), python=platform.python_version(),
                packages={p: version(p) for p in ("lightgbm", "numpy", "numba", "scipy", "scikit-learn")},
                files={k: sha256((folder/k).read_bytes()).hexdigest() for k in ("panel.npz", *derived)})
    (folder/"manifest.json").write_bytes(h.encode(info))


def verify(folder, refits=False):
    info = json.loads((folder/"manifest.json").read_bytes())
    if (info["inputs"] != inputs() or info["panel_sha256"] != sources.PANEL_SHA256
            or info["fixed"] != list(FIXED) or info["tuned"] != list(TUNED)
            or info["audit"] != list(AUDIT)):
        raise ValueError("Unexpected inputs or method order")
    with np.load(folder/"panel.npz", allow_pickle=False) as archive:
        derived = analyze(archive, refits=refits)
    hashes = {k: sha256((folder/k).read_bytes()).hexdigest() for k in ("panel.npz", *derived)}
    if hashes != info["files"] or any((folder/k).read_bytes() != v for k, v in derived.items()):
        raise ValueError("Summary or checksum mismatch")
    for key, r in json.loads(derived["summary.json"])["primary"].items():
        print(key, r["mean"], r["low"], r["high"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("--out", type=Path, default=Path("results/033"))
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    if rp.calibrated_k() != K:
        raise ValueError("The simulation calibration differs")
    read_task.cache_clear()
    print("Verified", sources.verify_panel(), flush=True)
    if args.action == "run":
        run(args.out, args.jobs)
    verify(args.out, args.refit)


if __name__ == "__main__":
    main()
