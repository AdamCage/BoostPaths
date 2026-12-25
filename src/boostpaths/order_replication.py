"""Protocol 017. Repeat the full diagnostic training on independent simulated banks."""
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
from scipy.special import expit
from sklearn.ensemble import ExtraTreesRegressor

from . import engines, exposure, support_study
from .cli import dump, now, sha
from .features import _bag, _leaves, _ordered

METHODS = ("model", "amount", "history", "bag", "ordered", "shuffle1", "shuffle2", "shuffle3")
CONTRASTS = (("ordered", "permuted"), ("ordered", "bag"), ("ordered", "amount"),
             ("ordered", "history"), ("history", "model"), ("history", "amount"))
PRIMARY = "typical_up_ordered_permuted"


def snapshot():
    file = Path("experiments/017.json")
    cfg = support_study.read(file)
    parent, plan = support_study.snapshot()
    if (cfg["id"] != "017" or cfg["permutations"] != 3 or
            cfg["parent"] != "experiments/015.json"):
        raise ValueError("Invalid replication plan")
    names = (file, Path(cfg["protocol"]), Path("src/boostpaths/order_replication.py"),
             Path("results/015/manifest.json"))
    hashes = {**plan["inputs"], **{p.as_posix(): sha(p) for p in names}}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return cfg, parent, dict(inputs=hashes, protocol_sha256=digest)


def features(cfg, alg, plan, sign):
    train, labels, amounts = exposure.training(plan, 9, sign)
    model = engines.fit(alg, train, labels, plan.seed, iterations=cfg["iterations"])
    x, requested = plan.query.X, plan.query.amount
    base, hist = exposure.neighborhood(train, amounts, x, requested)
    path = engines.prediction_path(alg, model, x)
    final = engines.margin(alg, model, x)
    tol = 2.e-5 if alg == "xgboost" else 1.e-10
    np.testing.assert_allclose(path.raw[:, -1], final, atol=tol, rtol=0.)
    observed = engines._leaf(alg, model, train)
    counts = np.maximum(observed.max(axis=0), path.leaf.max(axis=0)) + 1
    leaves = _leaves(observed, path.leaf, counts)
    v = path.increments
    q = expit(final)
    fields = dict(model=np.column_stack([base, q]), amount=requested[:, None],
                  history=hist, leaves=leaves, bag=_bag(v), ordered=_ordered(v, path.bias, final)[1])
    for i, seed in enumerate(np.random.SeedSequence(plan.shuffle).spawn(3), start=1):
        perm = np.random.default_rng(seed).permutation(v.shape[1])
        fields[f"shuffle{i}"] = _ordered(v[:, perm], path.bias, final)[1]
    return fields, np.abs(q - exposure.truth(plan.query, sign))


def flatten(panels):
    return ({k: np.vstack([p[0][k] for p in panels]) for k in panels[0][0]},
            np.stack([p[1] for p in panels]))


def diagnose(cfg, alg, train, y, test):
    seed = int(np.random.SeedSequence([cfg["seed"], 2, cfg["algorithms"].index(alg), 0])
               .generate_state(1)[0])
    scores = []
    for method in METHODS:
        names = (exposure.BLOCKS["bag"] + (method,) if method.startswith("shuffle")
                 else exposure.BLOCKS[method])
        reg = ExtraTreesRegressor(**cfg["regressor"], n_jobs=1, random_state=seed)
        reg.fit(np.column_stack([train[k] for k in names]), y.ravel())
        scores.append(reg.predict(np.column_stack([test[k] for k in names])))
    return np.stack(scores).reshape(len(scores), -1, cfg["queries"]).transpose(1, 0, 2)


def settings(cfg, parent, block):
    seed = int(np.random.SeedSequence([cfg["seed"], block]).generate_state(1)[0])
    return dict(parent, seed=seed, n_high=parent['n_high'], replicates=cfg["test_panels"])


def block_task(task):
    cfg, parent, block, alg = task
    params = settings(cfg, parent, block)
    train, test, masks = [], [], []
    for source, dest, n in [(True, train, params["source_replicates"]),
                            (False, test, params["replicates"])]:
        for rep in range(n):
            plan = exposure.design(params, source, rep)
            for sign in params["worlds"].values():
                dest.append(features(params, alg, plan, sign))
                if not source:
                    masks.append(exposure.typical(plan.past.X, plan.query.X))
    x, y = flatten(train)
    inputs, truth = flatten(test)
    scores = diagnose(params, alg, x, y, inputs)
    values = np.concatenate((truth[:, None, :], scores), axis=1)
    if not np.isfinite(values).all():
        raise ValueError("Missing or non-finite ranks")
    return np.argsort(-values, axis=2, kind="stable").astype(np.uint16), np.stack(masks)


def rows_for_panel(order, mask, tags):
    for segment, included in [("all", np.ones_like(mask)), ("typical", mask)]:
        size = int(included.sum())
        k = size // 10
        if not k:
            raise ValueError("No requests to review")
        top = order[included[order]].reshape(len(order), size)[:, :k]
        count = np.isin(top[1:], top[0]).sum(axis=1)
        yield {**tags, "segment": segment, "size": size, "k": k,
               **dict(zip(METHODS, map(int, count), strict=True))}


def summarize(cfg, parent, rows):
    pairs, output = [], {}
    n = cfg["blocks"]
    draws = np.random.default_rng([cfg["seed"], 1]).integers(
        n, size=(cfg["bootstrap_resamples"], n))
    for segment, world in product(("all", "typical"), parent["worlds"]):
        subset = [r for r in rows if r["segment"] == segment and r["world"] == world]
        expected = list(product(range(n), parent["algorithms"], range(cfg["test_panels"])))
        if [(r["block"], r["algorithm"], r["replicate"]) for r in subset] != expected:
            raise ValueError("Incomplete panel design")
        data = np.array([[r[m] / r["k"] for m in METHODS] for r in subset])
        data = data.reshape(n, len(parent["algorithms"]), cfg["test_panels"], len(METHODS))
        rec = dict(zip(METHODS, data.mean(axis=2).transpose(2, 0, 1), strict=True))
        rec["permuted"] = (rec["shuffle1"] + rec["shuffle2"] + rec["shuffle3"]) / 3.
        for first, second in CONTRASTS:
            diff = rec[first] - rec[second]
            block_means = diff.mean(axis=1)
            lo, hi = np.quantile(block_means[draws].mean(axis=1), [.025, .975])
            key = f"{segment}_{world}_{first}_{second}"
            output[key] = {"first": rec[first].mean(), "second": rec[second].mean(),
                           "gain": block_means.mean(), "low": lo, "high": hi,
                           "positive": int((block_means > 1e-14).sum()),
                           "by_algorithm": dict(zip(parent["algorithms"], diff.mean(axis=0),
                                                   strict=True))}
            pairs.extend(dict(comparison=key, block=i, first=a, second=b, gain=a-b)
                         for i, (a, b) in enumerate(zip(rec[first].mean(axis=1),
                                                        rec[second].mean(axis=1), strict=True)))
    return pairs, output


def calculate(cfg, parent, workers):
    tasks = [(cfg, parent, i, a) for i in range(cfg["blocks"]) for a in parent["algorithms"]]
    panels = list(product(range(cfg["test_panels"]), parent["worlds"]))
    all_orders, all_masks, rows = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for task, (orders, masks) in zip(tasks, pool.map(block_task, tasks), strict=True):
            _, _, block, alg = task
            for (rep, world), order, mask in zip(panels, orders, masks, strict=True):
                tags = dict(block=block, algorithm=alg, replicate=rep, world=world)
                rows.extend(rows_for_panel(order, mask, tags))
            all_orders.append(orders)
            all_masks.append(masks)
            if alg == parent["algorithms"][-1]:
                print(f"Block {block+1}/{cfg['blocks']}", flush=True)
    pairs, result = summarize(cfg, parent, rows)
    return dict(metrics=rows, blocks=pairs), np.vstack(all_orders), np.vstack(all_masks), result


def files(tables, orders, masks):
    for name, rows in tables.items():
        stream = StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        yield f"{name}.csv", stream.getvalue().encode("utf-8")
    stream = BytesIO()
    np.savez_compressed(stream, orders=orders, masks=masks, columns=np.array(("truth", *METHODS)))
    yield "orders.npz", stream.getvalue()


def run(action, out, workers):
    cfg, parent, basis = snapshot()
    lock = out / "protocol.lock.json"
    if action == "freeze":
        out.mkdir(exist_ok=True, parents=True)
        if any(out.iterdir()):
            raise ValueError("Choose an empty directory")
        dump(lock, dict(frozen_utc=now(), **basis))
        print("Frozen", basis["protocol_sha256"])
        return
    frozen = support_study.read(lock)
    if any(frozen[k] != v for k, v in basis.items()):
        raise ValueError("Protocol inputs changed")
    if action == "run" and any(p != lock for p in out.iterdir()):
        raise ValueError("Use a fresh frozen directory")
    started = now()
    records, orders, masks, summary = calculate(cfg, parent, workers)
    if snapshot()[2] != basis:
        raise ValueError("Protocol changed during the experiment")
    hashes = {}
    for name, payload in files(records, orders, masks):
        path = out / name
        if action == "run":
            path.write_bytes(payload)
        elif path.read_bytes() != payload:
            raise ValueError(f"{name} differs from refits")
        hashes[name] = sha(path)
    fields = dict(id=cfg["id"], protocol_sha256=basis["protocol_sha256"],
                  protocol_lock_sha256=sha(lock), files=hashes, primary=summary[PRIMARY],
                  outcome=summary)
    manifest = out / "manifest.json"
    if action == "run":
        dump(manifest, dict(started_utc=started, finished_utc=now(), jobs=workers,
                            python=platform.python_version(), **fields))
    else:
        saved = support_study.read(manifest)
        if any(saved[k] != v for k, v in fields.items()):
            raise ValueError("Result summary differs")
    print(action, summary[PRIMARY])


if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "verify"))
    parser.add_argument("--out", type=Path, default=Path("results/017"))
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    run(args.action, args.out, args.jobs)
