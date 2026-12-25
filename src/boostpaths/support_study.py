"""Protocol 015. Train synthetic diagnostic regressors and measure error retrieval."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
from io import BytesIO, StringIO
from itertools import product
import json
import os
from pathlib import Path
import platform

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from .cli import dump, now, sha
from .exposure import BLOCKS, METHODS, TARGETS, design, panel

IDENT = "015"
EVIDENCE = ("q", "q25", "p", "p25", "amount", "ratio", "total_ratio", "radius",
            "amount_count", "at_least", "joint_radius", "joint_count", "typical")
CONTRASTS = (("history", "model"), ("history", "amount"), ("amount", "model"),
             ("ordered", "path"), ("ordered", "permuted"), ("ordered", "history"),
             ("leaves", "history"), ("bag", "leaves"), ("path", "model"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def snapshot():
    cfg_path = Path("experiments/015.json")
    cfg = read(cfg_path)
    if cfg["id"] != IDENT:
        raise ValueError("Wrong protocol")
    names = ("support_study", "exposure", "engines", "features", "paths", "worlds", "cli")
    inputs = [cfg_path, Path(cfg["protocol"]), Path("research/worlds.md"),
              Path("research/engines.md"), Path("research/features.md"), Path("pyproject.toml"),
              Path("env/transfer/pyproject.toml"), Path("env/transfer/uv.lock"),
              *(Path("src/boostpaths") / f"{name}.py" for name in names)]
    hashes = {p.as_posix(): sha(p) for p in inputs}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return cfg, dict(inputs=hashes, protocol_sha256=digest)


def keys(cfg, source):
    size = cfg["source_replicates"] if source else cfg["replicates"]
    levels = (9,) if source else cfg["n_high"]
    return list(product(cfg["algorithms"], range(size), levels, cfg["worlds"]))


def compute(task):
    cfg, source, key = task
    algorithm, rep, n, world = key
    return panel(cfg, algorithm, design(cfg, source, rep), n, cfg["worlds"][world])


def stack(records, target):
    blocks = {name: np.vstack([r[0][target][name] for r in records])
              for name in records[0][0][target]}
    return blocks, np.concatenate([r[1][target] for r in records])


def regress(job):
    """The diagnostic learner never receives test outcomes or mechanism indicators."""
    cfg, algorithm, target, train, y, test = job
    seed = int(np.random.SeedSequence([cfg["seed"], 2, cfg["algorithms"].index(algorithm),
                                       TARGETS.index(target)]).generate_state(1)[0])
    scores = {}
    for method, fields in BLOCKS.items():
        reg = ExtraTreesRegressor(**cfg["regressor"], n_jobs=1, random_state=seed)
        reg.fit(np.column_stack([train[k] for k in fields]), y)
        scores[method] = reg.predict(np.column_stack([test[k] for k in fields]))
    return algorithm, target, scores


def jobs(cfg, source, test):
    for algorithm, target in product(cfg["algorithms"], TARGETS):
        t, y = stack([v for k, v in source.items() if k[0] == algorithm], target)
        x, _ = stack([v for k, v in test.items() if k[0] == algorithm], target)
        yield cfg, algorithm, target, t, y, x


def sort_rows(truth, predicted):
    if set(predicted) != set(METHODS):
        raise ValueError("Missing or unexpected diagnostic method")
    values = np.stack([truth, *(predicted[m] for m in METHODS)])
    if not np.isfinite(values).all() or values.shape[1] > np.iinfo(np.uint16).max:
        raise ValueError("Invalid panel")
    return np.argsort(-values, axis=1, kind="stable").astype(np.uint16)


def hits(orders, mask):
    """Restrict the original stable ordering to a subgroup, then form both deciles."""
    k = int(mask.sum() // 10)
    if k < 1:
        raise ValueError("Empty subgroup decile")
    selected = orders[mask[orders]].reshape(len(orders), -1)[:, :k]
    success = np.isin(selected[1:], selected[0]).sum(axis=1)
    return dict(k=k, **dict(zip(METHODS, map(int, success), strict=True)))


def batches(orders):
    """Top-one agreement for successive, disjoint batches of nine."""
    n = orders.shape[1] // 9
    ranks = np.argsort(orders, axis=1)
    picks = ranks[:, :n*9].reshape(len(orders), n, 9).argmin(axis=2)
    counts = (picks[1:] == picks[0]).sum(axis=1)
    return dict(k=n, **dict(zip(METHODS, map(int, counts), strict=True)))


def collect(cfg, test, predictions):
    results = {name: [] for name in ("metrics", "typical", "batches", "segments")}
    ranks, values = [], []
    for algorithm in cfg["algorithms"]:
        subset = [(key, r) for key, r in test.items() if key[0] == algorithm]
        for i, (key, (_, targets, direct, evidence)) in enumerate(subset):
            _, rep, high, world = key
            tags = dict(algorithm=algorithm, replicate=rep, n_high=high, world=world)
            values.append(evidence)
            x = dict(zip(EVIDENCE, evidence.T, strict=True))
            central = x["typical"].astype(bool)
            for name, mask in (("inside", central), ("outside", ~central)):
                if not mask.any():
                    raise ValueError("Degenerate segment")
                results["segments"].append({
                    **tags, "segment": name, "size": int(mask.sum()),
                    "no_amount": int((x["amount_count"][mask] == 0).sum()),
                    "no_joint": int((x["joint_count"][mask] == 0).sum()),
                    "mean_joint": float(x["joint_count"][mask].mean()),
                    "mean_error": float(targets["error"][mask].mean()),
                    "mean_response": float(targets["response"][mask].mean()),
                })
            for target in TARGETS:
                scores = predictions[algorithm, target]
                start = i * cfg["queries"]
                predicted = {name: a[start:start+cfg["queries"]] for name, a in scores.items()}
                orders = sort_rows(targets[target], {**predicted, **direct})
                ranks.append(orders)
                row = {**tags, "target": target}
                results["metrics"].append({**row, **hits(orders, np.ones_like(central))})
                if high == 9:
                    results["typical"].append({**row, **hits(orders, central)})
                    results["batches"].append({**row, **batches(orders)})
    return results, np.stack(ranks), np.stack(values)


def summarize(cfg, rows, draws):
    cells = {}
    for row in rows:
        key = row["n_high"], row["world"], row["target"]
        pair = row["replicate"], row["algorithm"]
        if pair in cells.setdefault(key, {}):
            raise ValueError("Duplicate panel")
        cells[key][pair] = [row[m] / row["k"] for m in METHODS]
    summary = {}
    for (n, world, target), pairs in cells.items():
        matrix = np.array([[pairs[r, a] for a in cfg["algorithms"]]
                           for r in range(cfg["replicates"])])
        means = matrix.mean(axis=(0, 1))
        by_engine = {a: dict(zip(METHODS, vals, strict=True))
                     for a, vals in zip(cfg["algorithms"], matrix.mean(axis=0), strict=True)}
        deltas = {}
        for first, second in CONTRASTS:
            diff = (matrix[:, :, METHODS.index(first)] - matrix[:, :, METHODS.index(second)])
            per_rep = diff.mean(axis=1)
            low, high = np.quantile(per_rep[draws].mean(axis=1), [.025, .975])
            # A tie in integer counts is a tie even when differencing ratios rounds off.
            deltas[f"{first}_{second}"] = {
                "mean": per_rep.mean(), "low": low, "high": high,
                "positive": int((per_rep > 1e-14).sum()),
                "negative": int((per_rep < -1e-14).sum()),
            }
        summary[f"{n}_{world}_{target}"] = {
            "recall": dict(zip(METHODS, means, strict=True)),
            "contrasts": deltas, "by_algorithm": by_engine,
        }
    return summary


def calculate(cfg, workers):
    source, test = {}, {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for is_source, dest in [(True, source), (False, test)]:
            plan = keys(cfg, is_source)
            tasks = ((cfg, is_source, key) for key in plan)
            for i, (key, record) in enumerate(zip(plan, pool.map(compute, tasks), strict=True), 1):
                dest[key] = record
                if i % 108 == 0:
                    print("source" if is_source else "test", i, "/", len(plan), flush=True)
        predictions = {}
        for alg, target, scores in pool.map(regress, jobs(cfg, source, test)):
            predictions[alg, target] = scores
            print("diagnostics", alg, target, flush=True)
    records, orders, evidence = collect(cfg, test, predictions)
    draws = np.random.default_rng([cfg["seed"], 3]).integers(
        cfg["replicates"], size=(cfg["bootstrap_resamples"], cfg["replicates"]))
    summary = {k: summarize(cfg, records[k], draws) for k in ("metrics", "batches", "typical")}
    return records, orders, evidence, summary


def files(records, orders, evidence):
    for name, rows in records.items():
        s = StringIO(newline="")
        writer = csv.DictWriter(s, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        yield f"{name}.csv", s.getvalue().encode("utf-8")
    for name, matrix, columns in (("orders", orders, ("truth", *METHODS)),
                                  ("panels", evidence, EVIDENCE)):
        buf = BytesIO()
        np.savez_compressed(buf, data=matrix, columns=np.array(columns))
        yield f"{name}.npz", buf.getvalue()


def run(action, out, workers):
    cfg, basis = snapshot()
    lock = out / "protocol.lock.json"
    if action == "freeze":
        out.mkdir(exist_ok=True, parents=True)
        if any(out.iterdir()):
            raise ValueError("Choose an empty directory")
        dump(lock, dict(frozen_utc=now(), **basis))
        print("Frozen", basis["protocol_sha256"])
        return
    frozen = read(lock)
    if any(frozen[k] != v for k, v in basis.items()):
        raise ValueError("Protocol inputs changed")
    if action == "run" and any(p != lock for p in out.iterdir()):
        raise ValueError("Use a fresh frozen directory")
    started = now()
    records, orders, evidence, summary = calculate(cfg, workers)
    if snapshot()[1] != basis:
        raise ValueError("Inputs changed during fitting")
    hashes = {}
    for name, payload in files(records, orders, evidence):
        path = out / name
        if action == "run":
            path.write_bytes(payload)
        elif path.read_bytes() != payload:
            raise ValueError(f"{name} differs from refits")
        hashes[name] = sha(path)
    main = summary["metrics"]["9_up_error"]["contrasts"]["history_model"]
    fields = dict(id=IDENT, protocol_sha256=basis["protocol_sha256"],
                  protocol_lock_sha256=sha(lock), files=hashes, primary=main, outcome=summary)
    manifest = out / "manifest.json"
    if action == "run":
        dump(manifest, dict(started_utc=started, finished_utc=now(), jobs=workers,
                            python=platform.python_version(), **fields))
    else:
        saved = read(manifest)
        if any(saved[k] != v for k, v in fields.items()):
            raise ValueError("Result summary differs")
    print(action, main)


if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "verify"))
    parser.add_argument("--out", type=Path, default=Path("results/015"))
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    run(args.action, args.out, args.jobs)
