"""Six-path sensitivity experiment. Run in the pinned regularization environment."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
from hashlib import sha256
import json
from pathlib import Path
import time

from research.validation078 import bench, panel
from research.ablation077 import run as earlier
from research.sparse072.controls import _Control
from research.hybrid071.analyze import interval
from boostpaths.contrast import ContrastBoost
from boostpaths.pathcontrast import path_weights
from boostpaths.pulse import PulsePath
import numpy as np
import pandas as pd

OUT = Path("results/083")
CACHE = Path("outputs/search083")
MODELS = ("pulse", *bench.run.BASELINES)


def configs(name, n, seed):
    if name == "pulse":
        return [(ContrastBoost, dict(policy="tree")), (PulsePath, {}),
                (ContrastBoost, dict(policy="tree", depth=8, l2=6., learning_rate=.05)),
                (PulsePath, dict(depth=3, l2=1., learning_rate=.10, history=False)),
                (PulsePath, dict(depth=5, l2=12., learning_rate=.04, penalty=2.04)),
                (ContrastBoost, dict(policy="tree", depth=7, l2=3., learning_rate=.12))]
    opts = bench.baselines._configs(name, n, seed)
    # Depth, leaves, shrinkage, regularization, fraction of features.
    for depth, leaves, eta, reg, frac in ((8, 63, .05, 6., 1.), (3, 5, .10, 1., 1.),
                                           (5, 15, .04, 12., .85), (7, 31, .12, 3., .85)):
        p = dict(opts[0], learning_rate=eta)
        if name == "catboost":
            p.update(depth=depth, l2_leaf_reg=reg, rsm=frac)
        elif name == "xgboost":
            p.update(max_depth=depth, reg_lambda=reg, colsample_bytree=frac)
        else:
            p.update(num_leaves=leaves, lambda_l2=reg, feature_fraction=frac)
        opts.append(p)
    return opts


def fit_one(name, config, seed, x, y, length, valid=None):
    if name != "pulse":
        return bench.baselines._train(name, config, x, y, int(length), valid)
    cls, kwargs = config
    m = cls(random_state=seed, n_estimators=int(length), **kwargs).fit(x, y, eval_set=valid)
    return m, m.validation_loss_


def candidate(name, x, y, train, val, seed):
    params = configs(name, len(train), seed)
    curves = []
    a, b = x[train], y[train]
    valid = x[val], y[val]
    for config in params:
        _, curve = fit_one(name, config, seed, a, b, 768, valid)
        curves.append(np.asarray(curve, dtype=float))
        del _
    prior_rounds, prior_weights = path_weights(curves[:2], len(val))
    rounds, weights = path_weights(curves, len(val))
    np.testing.assert_array_equal(prior_rounds, rounds[:2])
    models = [fit_one(name, config, seed, x, y, length)[0]
              for config, length in zip(params, rounds, strict=True)]

    def predict(test):
        if name == "pulse":
            logits = [m.decision_function(test) for m in models]
            return (sum(w*f for w, f in zip(prior_weights, logits[:2], strict=True)),
                    sum(w*f for w, f in zip(weights, logits, strict=True)))
        return (_Control(name, models[:2], prior_weights).decision_function(test),
                _Control(name, models, weights).decision_function(test))

    return predict, dict(rounds=rounds.tolist(), weights=weights.tolist(),
                         prior_weights=prior_weights.tolist(), evaluated=list(map(len, curves)))


def previous():
    records = {}
    for folder in ("072", "077", "078"):
        with gzip.open(f"results/{folder}/runs.jsonl.gz", "rt") as src:
            for r in map(json.loads, src):
                tag = "078" if folder == "078" else "077"
                if (r["model"] not in MODELS or (tag == "077" and
                        (r["task"] not in earlier.tasks() or r["stage"] != "transfer"))):
                    continue
                key = (tag, r["task"], r["seed"], r["model"])
                value = r["first"] if tag == "078" else r
                if key in records:
                    raise ValueError(f"Duplicate {key}")
                records[key] = (value["pred_hash"], value["logloss"], r["data_hash"],
                                r["attempts"][0]["cpu"] if tag == "078" else r["cpu"])
    if len(records) != 78 * 3 * len(MODELS):
        raise ValueError("Missing previous fits")
    return records


def measure(job, prior, stamp, replay):
    tag, task, seed, name = job
    file = CACHE / f"{tag}-{task}-{seed}-{name}.json"
    if file.exists() and not replay:
        row = json.loads(file.read_bytes())
        if row["stamp"] != stamp:
            raise ValueError(f"Stale {file}")
        return row
    loader = panel if tag == "078" else earlier.panel
    x, y, test, yt = loader.load_split(task, seed)
    train, val = bench.split(x, y, seed) if tag == "078" else bench.run.inner_split(x, seed)
    data = [x, y, test, yt] + ([] if tag == "078" else [train, val])
    if bench.run.digest(*data) != prior[2]:
        raise ValueError(f"Changed data {job}")
    start = time.process_time()
    predict, details = candidate(name, x, y, train, val, seed)
    cpu = time.process_time() - start
    base, full = predict(test)
    raw = bench.metrics(base, yt)
    if raw["pred_hash"] != prior[0] or abs(raw["logloss"] - prior[1]) > 1e-12:
        raise ValueError(f"Did not reproduce two paths {job}")
    row = dict(stage=tag, task=task, seed=seed, model=name, two=raw["logloss"],
               reference=prior[0], cpu=cpu, stamp=stamp, **details, **bench.metrics(full, yt))
    if not replay:
        tmp = file.with_suffix(".tmp")
        tmp.write_bytes(bench._json(row))
        tmp.replace(file)
    return row


def signature():
    files = [Path(__file__), Path(__file__).with_name("plan.md"), Path("results/078/protocol.json")]
    files += [Path(f"results/{tag}/runs.jsonl.gz") for tag in ("072", "077", "078")]
    return dict(hashes={f.name if f.suffix != ".gz" else f.as_posix(): bench._source_hash(f)
                        if f.suffix != ".gz" else sha256(f.read_bytes()).hexdigest() for f in files},
                settings=bench.signature(), earlier=earlier.signature())


def audit(rows, stamp):
    expected = previous()
    for r in rows:
        prior = expected.pop(tuple(r[k] for k in ("stage", "task", "seed", "model")))
        if (r["stamp"] != stamp or prior[0] != r["reference"] or abs(prior[1]-r["two"]) > 1e-12
                or len(r["weights"]) != len(r["rounds"]) or len(r["weights"]) != 6
                or min(r["weights"]) < 0 or abs(sum(r["weights"])-1) > 1e-10
                or not all(1 <= n <= t <= 768 for n, t in zip(r["rounds"], r["evaluated"], strict=True))
                or not np.isfinite(r["logloss"]) or not bench._hash_ok(r["pred_hash"])):
            raise ValueError("Broken record")
    if expected:
        raise ValueError("Missing results")


def paired(d, count):
    low, high = interval(d, 1-.05/count)
    loo = (d.sum()-d)/(len(d)-1)
    return dict(delta=d.mean(), low=low, high=high, wins=(d < -1e-12).sum(),
                losses=(d > 1e-12).sum(), median=d.median(), loo_high=loo.max(), loo_low=loo.min())


def report(rows, stamp, build):
    audit(rows, stamp)
    table = pd.DataFrame(rows)
    table["extra_weight"] = table.weights.apply(lambda v: sum(v[2:]))
    grouped = table.groupby(["stage", "task", "model"], as_index=False)
    tasks = grouped[["two", "logloss", "brier", "auc", "cpu", "extra_weight"]].mean()
    results = []
    for tag, data in tasks.groupby("stage"):
        six = data.pivot(index="task", columns="model", values="logloss")
        for name in MODELS:
            s = data[data.model == name]
            r = dict(stage=tag, model=name, **s.mean(numeric_only=True).to_dict())
            r.update({"expanded_"+k: v for k, v in paired(s.logloss-s.two, 4).items()})
            if name != "pulse":
                r.update(paired(six.pulse-six[name], 3))
            results.append(r)
    effects = pd.DataFrame(results)
    for name, frame in (("effects", effects), ("tasks", tasks)):
        blob = frame.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        target = OUT / (name+".csv")
        if build:
            target.write_bytes(blob)
        elif blob != target.read_bytes():
            raise ValueError(f"Different table {name}")
    print(effects.round(6).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for arg in ("freeze", "build", "replay"):
        mode.add_argument("--"+arg, action="store_true")
    parser.add_argument("--workers", type=int, default=14)
    args = parser.parse_args()
    protocol = OUT / "protocol.json"
    archive = OUT / "runs.jsonl.gz"
    stamp = sha256(bench._json(signature())).hexdigest()
    if args.freeze:
        with protocol.open("xb") as f:
            f.write(bench._json(signature()))
        return
    if stamp != sha256(protocol.read_bytes()).hexdigest():
        raise ValueError("Protocol changed")
    if not args.build:
        with gzip.open(archive, "rt") as file:
            saved = list(map(json.loads, file))
        report(saved, stamp, False)
        if not args.replay:
            return
    prior = previous()
    jobs = sorted(prior, key=lambda j: -prior[j][-1])
    bench.warm()
    CACHE.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers, initializer=bench.warm) as pool:
        futures = [pool.submit(measure, j, prior[j], stamp, args.replay) for j in jobs]
        for i, f in enumerate(as_completed(futures)):
            f.result()
            if i % 20 == 0:
                print(i+1, len(futures), flush=True)
        rows = [f.result() for f in futures]
    if args.build:
        report(rows, stamp, True)
        archive.write_bytes(gzip.compress(b"".join(map(bench._json, rows)), mtime=0))
    else:
        for a, b in zip(rows, saved, strict=True):
            if any(a[k] != b[k] for k in a if k != "cpu"):
                raise ValueError("Different refit")


if __name__ == "__main__":
    main()
