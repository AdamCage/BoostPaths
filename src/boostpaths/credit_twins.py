"""Experiment 016. Equal model inputs under a change of firm scale."""
import argparse
import csv
import hashlib
from importlib.metadata import version
import io
import json
from pathlib import Path
import platform

import numpy as np
from scipy.special import expit, logit

from . import engines
from .cli import dump, now, sha
from .worlds import Sample, generate, scenario


def twins(cfg):
    """Match two firms at equal ratios, plus the first firm at a larger request."""
    n = cfg["n_pairs"]
    pool = generate("credit", 4*n, cfg["query_seed"])
    keep = np.flatnonzero(pool.revenue <= 200)[:n]
    if len(keep) != n:
        raise ValueError("Too few firms with revenue <= 200")
    X, revenue, debt = pool.X[keep], pool.revenue[keep], pool.debt[keep]
    revenue[0], debt[0] = 125, 25
    X[0, 2:] = [.2, .1, 1.6, .4, .5, .5, .5, .5]
    first = scenario(Sample(X, None, None, None, revenue, debt), 25)
    other = scenario(Sample(first.X, None, None, None, 2*revenue, 2*debt), 50)
    control = scenario(first, 50)
    np.testing.assert_array_equal(first.X, other.X)
    np.testing.assert_array_equal(first.p, other.p)
    if np.any(control.p <= first.p):
        raise ValueError("Expected a positive same-firm response")
    return first, other, control


def scaled_probability(sample, multiplier):
    """Only requests above 25 receive the additional log-odds term."""
    extra = np.log(multiplier) * np.maximum(sample.amount-25, 0) / 25
    return np.where(extra == 0, sample.p, expit(logit(sample.p) + extra))


def oracle_error(p, r):
    """Balanced-prior Bayes error for the two specified product Bernoulli laws."""
    p, r = np.asarray(p), np.asarray(r)
    if p.shape != r.shape or p.ndim != 1 or len(p) > 12:
        raise ValueError("Expected matching vectors of at most 12 probabilities")
    y = (np.arange(2**len(p))[:, None] >> np.arange(len(p))) & 1
    mass0 = np.where(y, p, 1-p).prod(axis=1)
    mass1 = np.where(y, r, 1-r).prod(axis=1)
    return float(np.minimum(mass0, mass1).sum() / 2)


def history(cfg, high, first, other):
    """Generate coupled training labels and describe the observed design."""
    n, seed = cfg["n_train"], cfg["train_seed"]
    train = generate("credit", n, seed, n_high=high)
    u = np.random.default_rng(np.random.SeedSequence(seed).spawn(4)[3]).random(n)
    np.testing.assert_array_equal(train.y, u < train.p)
    hidden = scaled_probability(train, cfg["odds_multiplier_at_50"])
    labels = (u < hidden).astype(np.int8)
    mask = train.amount > 25
    if mask.sum() != high or np.any(labels[~mask] != train.y[~mask]):
        raise ValueError("Mismatch outside the elevated amounts")
    p, r = train.p[mask], hidden[mask]
    # Bhattacharyya affinity of two products gives bounds without 2**100 rows.
    rho = np.prod(np.sqrt(p*r) + np.sqrt((1-p)*(1-r)))
    row = dict(n_high=high, train=n, changed_labels=int(np.sum(labels != train.y)),
               bayes_error=oracle_error(p, r) if high <= 12 else "",
               lower=(1 - np.sqrt(max(0., 1-rho*rho))) / 2, upper=rho / 2)
    near = np.abs(train.X[:, [0, 2]] - first.X[0, [0, 2]]) <= cfg["ratio_radius"]
    near = near.all(axis=1)
    row["near_ratios"] = int(near.sum())
    for item in (first, other):
        a = item.amount[0]
        window = np.abs(train.amount-a) <= cfg["amount_radius"]
        row[f"near_{int(a)}"] = int(window.sum())
        row[f"joint_{int(a)}"] = int((near & window).sum())
    inputs = [dict(n_high=high, row=i, amount=train.amount[i], p0=train.p[i],
                   p1=hidden[i], y0=train.y[i], y1=labels[i]) for i in np.flatnonzero(mask)]
    return train, labels, row, inputs


def inspect(algorithm, model, first, other, control, iterations):
    """Collect paths in one call. Verify every pair, tree and attribution."""
    n = len(first.X)
    X = np.vstack([s.X for s in (first, other, control)])
    path = engines.prediction_path(algorithm, model, X)
    raw = engines.margin(algorithm, model, X)
    shap = engines._shap(algorithm, model, X)
    if (path.raw.shape != (3*n, iterations) or path.leaf.shape != path.raw.shape
            or path.increments.shape != path.raw.shape or shap.shape != (3*n, X.shape[1]+1)):
        raise ValueError("Unexpected trajectory or attribution shape")
    for a in (path.leaf, path.increments, path.raw, raw, shap):
        if not np.isfinite(a).all():
            raise ValueError("Non-finite model output")
        np.testing.assert_array_equal(a[:n], a[n:2*n])
    tol = 2e-5 if algorithm == "xgboost" else 1e-10
    np.testing.assert_allclose(path.raw[:, -1], raw, rtol=0, atol=tol)
    np.testing.assert_allclose(shap.sum(axis=1), raw, rtol=0, atol=tol)
    return path, expit(raw.reshape(3, n))


def compute(cfg):
    first, other, control = twins(cfg)
    hidden = scaled_probability(other, cfg["odds_multiplier_at_50"])
    bound = (hidden-first.p) / 2
    data = {k: [] for k in ("pairs", "history", "elevated", "predictions", "traces")}
    for i, x in enumerate(first.X):
        data["pairs"].append(dict(
            pair=i, revenue25=first.revenue[i], debt25=first.debt[i],
            revenue50=other.revenue[i], debt50=other.debt[i],
            **{f"x{j+1}": v for j, v in enumerate(x)},
            p25=first.p[i], p50_ratio=other.p[i], p50_hidden=hidden[i],
            min_mean_absolute_error=bound[i], p50_same_ratio_world=control.p[i]))
    for high in cfg["n_high"]:
        train, labels, row, inputs = history(cfg, high, first, other)
        data["history"].append(row)
        data["elevated"].extend(inputs)
        for world, y in (("ratio", train.y), ("hidden", labels)):
            for algorithm in cfg["algorithms"]:
                keys = dict(n_high=high, world=world, algorithm=algorithm)
                model = engines.fit(algorithm, train.X, y, cfg["model_seed"],
                                    iterations=cfg["iterations"])
                path, (q, twin_q, same_q) = inspect(
                    algorithm, model, first, other, control, cfg["iterations"])
                p50 = hidden if world == "hidden" else other.p
                mae = (np.abs(q-first.p) + np.abs(twin_q-p50)) / 2
                if np.any(mae + 1e-14 < (p50-first.p)/2):
                    raise ValueError("Lower bound violated")
                n = len(q)
                for i in range(n):
                    data["predictions"].append(dict(
                        **keys, pair=i, q25=q[i], q50_twin=twin_q[i],
                        pair_mae=mae[i], q50_same=same_q[i],
                        changed_trees_same=int(np.sum(path.leaf[i] != path.leaf[2*n+i]))))
                for t in range(cfg["iterations"]):
                    record = dict(**keys, tree=t+1)
                    for tag, idx in (("first", 0), ("twin", n), ("same", 2*n)):
                        record[f"leaf_{tag}"] = path.leaf[idx, t]
                        record[f"step_{tag}"] = path.increments[idx, t]
                        record[f"raw_{tag}"] = path.raw[idx, t]
                    data["traces"].append(record)
    checks = len(data["predictions"])
    outcome = dict(pairs=len(first.X), fitted_models=checks // len(first.X),
                   pair_checks=checks, paired_tree_checks=checks*cfg["iterations"],
                   equal_inputs=True, equal_paths=True, equal_shap=True,
                   mean_pair_bound=float(bound.mean()), first_pair_bound=float(bound[0]))
    return data, outcome


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def snapshot():
    source = Path("experiments/016.json")
    cfg = read(source)
    if (cfg["id"] != "016" or tuple(cfg["algorithms"]) != engines.ALGORITHMS
            or cfg["n_high"] != [0, 9, 100] or cfg["n_pairs"] < 1
            or cfg["odds_multiplier_at_50"] <= 1):
        raise ValueError("Wrong twins design")
    paths = [source, Path(cfg["protocol"]), Path("research/worlds.md"),
             Path("pyproject.toml"), Path("env/transfer/pyproject.toml"),
             Path("env/transfer/uv.lock")]
    paths.extend(Path("src/boostpaths") / f"{m}.py" for m in
                 ("cli", "engines", "paths", "features", "worlds", "credit_twins"))
    hashes = {p.as_posix(): sha(p) for p in paths}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return cfg, dict(inputs=hashes, protocol_sha256=digest)


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def execute(action, out):
    cfg, basis = snapshot()
    lock = out / "protocol.lock.json"
    if action == "freeze":
        out.mkdir(exist_ok=True, parents=True)
        if any(out.iterdir()):
            raise ValueError("Use an empty directory")
        dump(lock, dict(frozen_utc=now(), **basis))
        print("Frozen", basis["protocol_sha256"])
        return
    if action not in ("run", "verify"):
        raise ValueError("Unknown action")
    locked = read(lock)
    if any(locked[k] != v for k, v in basis.items()):
        raise ValueError("Frozen plan differs")
    if action == "run" and any(p != lock for p in out.iterdir()):
        raise ValueError("Choose a fresh frozen directory")
    started = now()
    data, outcome = compute(cfg)
    if snapshot()[1] != basis or read(lock) != locked:
        raise ValueError("Inputs changed during computation")
    files = {}
    for key, rows in data.items():
        path = out / (key + ".csv")
        content = csv_bytes(rows)
        if action == "run":
            path.write_bytes(content)
        elif path.read_bytes() != content:
            raise ValueError(f"{path.name} differs from refits")
        files[path.name] = sha(path)
    evidence = dict(id=cfg["id"], protocol_sha256=basis["protocol_sha256"],
                    protocol_lock_sha256=sha(lock), files=files,
                    sizes={k: len(v) for k, v in data.items()}, outcome=outcome)
    manifest = out / "manifest.json"
    if action == "run":
        packages = (*cfg["algorithms"], "numpy", "scipy")
        dump(manifest, dict(started_utc=started, finished_utc=now(),
                            python=platform.python_version(),
                            versions={p: version(p) for p in packages}, **evidence))
    else:
        saved = read(manifest)
        if any(saved[k] != v for k, v in evidence.items()):
            raise ValueError("Unexpected manifest")
    print(action, outcome)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "run", "verify"])
    parser.add_argument("--out", type=Path, default=Path("results/016"))
    args = parser.parse_args()
    execute(args.action, args.out)
