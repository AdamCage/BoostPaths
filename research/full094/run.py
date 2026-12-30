"""Post-hoc factorial study of the sixth pure tree path on 092."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

from research.large092 import run as large
from research.holdout088 import bench
from boostpaths.compact_kernel import refit_leaves
from boostpaths.contrast import Tree
from boostpaths.contrast_kernel import bin_columns, grow
from boostpaths.pathcontrast import path_weights

import numpy as np
import pandas as pd
from scipy.special import expit

OUT = Path("results/094")
CACHE = Path("outputs/large092")
VARIANTS = ("base", "full", "scale", "both")


def tree_path(x, target, test, seed, variant, steps=768, valid=None):
    """Fixed depth-7 control. Return the loss curve and evaluation logits."""
    if variant not in VARIANTS:
        raise ValueError(variant)
    n = len(x)
    m = min(n, 16384)
    split = int(.7*m)
    penalty = 3.*(m/n if variant in ("scale", "both") else 1.)
    full = variant in ("both", "full") and n > m
    y = target.astype(float)
    start = float(np.log((y.sum()+.5)/((1-y).sum()+.5)))
    f = np.full(n, start)
    ft = np.full(len(test), start)
    bins, thresholds = bin_columns(x, 64)
    sizes = np.array(list(map(len, thresholds)), dtype=np.int64)
    active = np.flatnonzero(sizes)
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])
    losses, best = [], 0
    all_rows = np.arange(n)
    empty = np.zeros(0)
    for it in range(steps):
        sample = rng.choice(n, m, replace=False)
        a, b = sample[:split], sample[split:]
        p = expit(f[a])
        r, h = y[a]-p, np.maximum(1e-6, p*(1-p))
        columns = rng.permutation(active)[:max(1, int(np.ceil(.8*len(active))))]
        cols, ids, _ = grow(bins, sizes, columns, a, r, h, 7, penalty)
        if full:
            p = expit(f)
            values = refit_leaves(bins, cols, ids, all_rows, y-p, np.maximum(1e-6, p*(1-p)),
                                  all_rows[:0], empty, empty, 3.*(1+len(b)/len(a)), 0.)
        else:
            p = expit(f[b])
            values = refit_leaves(bins, cols, ids, a, r, h, b, y[b]-p,
                                  np.maximum(1e-6, p*(1-p)), 3., 1.)
        cuts = np.array([thresholds[c][i] for c, i in zip(cols, ids)], dtype=float)
        tree = Tree(cols, cuts, .12*values)
        f += tree.predict(x)
        ft += tree.predict(test)
        if valid is not None:
            losses.append(float(np.mean(np.logaddexp(0, ft)-valid*ft)))
            if losses[-1] < losses[best]:
                best = it
            if it-best >= 50:
                break
    return np.array(losses), ft


def fit(job):
    task, name = job
    with np.load(CACHE/(task+".npz"), allow_pickle=False) as arrays:
        x, y, test, yt = (arrays[k] for k in ("x", "y", "test", "yt"))
    seed = large.SEED
    train, val = bench.previous.split(x, y, seed)
    if name == "common":
        paths = large.wider.compact_paths(seed)[:5]
        curves = [p.fit(x[train], y[train], eval_set=(x[val], y[val])).validation_loss_ for p in paths]
        rounds = path_weights(curves, len(val))[0]
        raw = [p.set_params(n_estimators=int(count)).fit(x, y).decision_function(test)
               for p, count in zip(paths, rounds, strict=True)]
        return curves, raw, yt, len(val)
    start = time.process_time()
    curve, _ = tree_path(x[train], y[train], x[val], seed, name, valid=y[val])
    n = int(path_weights([curve], len(val))[0][0])
    _, out = tree_path(x, y, test, seed, name, n)
    return curve, out, time.process_time()-start


def collect(results, prior):
    rows = []
    for task, r in prior.items():
        curves, scores, yt, size = results[task, "common"]
        for name in VARIANTS:
            curve, f, cpu = results[task, name]
            rounds, weights = path_weights([*curves, curve], size)
            raw = sum(w*v for w, v in zip(weights, [*scores, f], strict=True))
            metrics = bench.metrics(raw, yt)
            if name == "base" and (metrics != r["six"] or rounds.tolist() != r["rounds"]
                                    or weights.tolist() != r["weights"]):
                raise ValueError(f"092 mismatch on {task}")
            rows.append(dict(task=task, variant=name, evaluated=len(curve), rounds=int(rounds[-1]),
                             cpu=cpu, weight=weights[-1], standalone=bench.metrics(f, yt)["logloss"],
                             **metrics))
    return rows


def signature():
    files = [Path(__file__), Path(__file__).with_name("plan.md"), Path("research/large092/run.py"),
             *[large.OUT/f for f in ("protocol.json", "runs.jsonl")]]
    return {f.parent.name + "/" + f.name: bench._source_hash(f) for f in files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for arg in ("freeze", "build", "replay"):
        mode.add_argument("--"+arg, action="store_true")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    protocol = OUT/"protocol.json"
    if args.freeze:
        with protocol.open("xb") as file:
            file.write(bench._json(signature()))
        return
    frozen = json.loads(protocol.read_bytes())
    # The original report inherited a different column order on JSON reload.
    # Preserve the registration. The only post-run changes are in report code.
    change = OUT/"report-fix.json"
    if change.exists():
        fix = json.loads(change.read_bytes())
        if frozen["full094/run.py"] == fix["before"]:
            frozen["full094/run.py"] = fix["after"]
    if frozen != signature():
        raise ValueError("Protocol changed")
    prior = {r["task"]: r for r in map(json.loads, (large.OUT/"runs.jsonl").read_bytes().splitlines())
             if r["model"] == "compact"}
    target = OUT/"runs.jsonl"
    if not args.build:
        rows = list(map(json.loads, target.read_bytes().splitlines()))
    if args.build or args.replay:
        setup = json.loads(large.PROTOCOL.read_bytes())
        if setup["setup"] != large.signature(True):
            raise ValueError("Changed inputs")
        if not all((CACHE/(t+".npz")).is_file() for t in prior):
            large.prepare()
        for task, ref in prior.items():
            with np.load(CACHE/(task+".npz"), allow_pickle=False) as arrays:
                if bench.run.digest(*[arrays[k] for k in ("x", "y", "test", "yt")]) != ref["data_hash"]:
                    raise ValueError(f"Input mismatch {task}")
        jobs = [(t, v) for t in prior for v in ("common", *VARIANTS)]
        with ProcessPoolExecutor(args.workers, initializer=bench.warm) as pool:
            result = dict(zip(jobs, pool.map(fit, jobs), strict=True))
        actual = collect(result, prior)
        if args.build:
            rows = actual
            target.write_bytes(b"".join(map(bench._json, rows)))
        elif [dict(r, cpu=None) for r in rows] != [dict(r, cpu=None) for r in actual]:
            raise ValueError("Replay mismatch")
    if [(r["task"], r["variant"]) for r in rows] != [(t, v) for t in prior for v in VARIANTS]:
        raise ValueError("Incomplete fit set")
    table = pd.DataFrame(rows)
    table["delta"] = table.logloss-table.task.map({t: r["six"]["logloss"] for t, r in prior.items()})
    if not (table[table.variant == "base"].delta == 0).all():
        raise ValueError("Baseline mismatch")
    summary = table[["task", "variant", "evaluated", "rounds", "cpu", "weight", "standalone",
                     "logloss", "brier", "auc", "delta"]]
    blob = summary.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
    if args.build:
        (OUT/"tasks.csv").write_bytes(blob)
    elif blob != (OUT/"tasks.csv").read_bytes():
        raise ValueError("Wrong summary")
    print(summary.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
