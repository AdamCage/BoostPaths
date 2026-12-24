"""Frozen simulation driver for experiments 007–009. Run 008 first."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib import import_module, metadata
from io import StringIO
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from . import engines
from .cli import dump, now, sha
from .paths import extract_path
from .worlds import generate, scenario


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def seeds(cfg, world, rep, *more):
    root = np.random.SeedSequence([cfg["seed"], cfg["worlds"].index(world), rep, *more])
    return [int(x) for x in root.generate_state(16)]


def corrupt(y, order, fraction):
    if not 0 <= fraction <= 1 or not np.array_equal(np.sort(order), np.arange(len(y))):
        raise ValueError("Invalid dose or permutation")
    value = y.copy()
    value[order[:round(len(y)*fraction)]] ^= 1
    return value


def loss(logit, y):
    return np.logaddexp(0., logit) - y*logit


def calibration(prob, y):
    k = np.minimum((10*prob).astype(int), 9)
    return np.abs(np.bincount(k, weights=prob-y)).sum() / len(k)


def divide(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)


def complexity(v, n):
    if v.ndim != 2 or v.shape != n.shape or v.shape[1] < 2 or np.any(n < 0):
        raise ValueError("Invalid contribution or leaf support matrix")
    diff2 = np.diff(v, axis=1)**2
    energy = (v*v).sum(axis=1)
    final = np.abs(v.sum(axis=1))
    A = np.maximum(0., np.abs(v).sum(axis=1)-final)
    return dict(A=A, B=np.maximum(0., -v[:, :-1]*v[:, 1:]).sum(axis=1),
                C=diff2.sum(axis=1), D=(diff2 / np.sqrt(n[:, 1:]+1.)).sum(axis=1),
                C_rel=divide(diff2.sum(axis=1), energy), energy=energy, absolute=final)


def stability(v, w):
    if v.shape != w.shape or v.ndim != 2:
        raise ValueError("Expected paired increments")
    delta = (v-w).cumsum(axis=1)
    last = delta[:, -1]
    t = v.shape[1]
    norm = np.linalg.norm(v, axis=1)*np.linalg.norm(w, axis=1)
    sv, sw = np.sign(v), np.sign(w)
    cos = divide((v*w).sum(1), norm).mean()
    null = divide(v.sum(1)*w.sum(1)/t, norm).mean()
    signs = (sv == sw).mean()
    signs_null = sum(((sv == i).mean(1)*(sw == i).mean(1)).mean() for i in (-1, 0, 1))
    return dict(endpoint_rmse=np.sqrt(np.mean(last**2)),
                prefix_rmse=np.sqrt(np.mean(delta**2)),
                shape_rmse=np.sqrt(np.mean((delta-last[:, None]*np.arange(1, t+1)/t)**2)),
                paired_product=(v*w).mean(), cosine=cos, cosine_null=null, cosine_gain=cos-null,
                signs=signs, signs_null=signs_null, signs_gain=signs-signs_null)


def paths(model, train, query):
    """Count full training rows in each query leaf, including empty leaves."""
    path = extract_path(model, query)
    np.testing.assert_allclose(path.raw[:, -1], engines.margin("catboost", model, query),
                               atol=1e-12, rtol=0)
    if path.bias != 0:
        raise ValueError("Expected a zero-bias booster")
    sizes = model.get_tree_leaf_counts().astype(np.int64)
    offsets = sizes.cumsum()-sizes
    train_ids = model.calc_leaf_indexes(train, thread_count=1)
    occupancy = np.bincount((train_ids+offsets).ravel(), minlength=int(sizes.sum()))
    counts = occupancy[path.leaf+offsets]
    return path.increments, counts


def observations(world, query, model, v, counts):
    raw = v.cumsum(1)[:, -1]
    result = {k: val.mean() for k, val in complexity(v, counts).items()}
    result.update(leaves=model.get_tree_leaf_counts().sum(), logloss=loss(raw, query.y).mean(),
                  risk=loss(raw, query.p).mean(), ece=calibration(expit(raw), query.y))
    if world == "credit":
        a, b = [scenario(query, amount) for amount in (25, 50)]
        diff = expit(engines.margin("catboost", model, b.X))-expit(engines.margin("catboost", model, a.X))
        result["response_mae"] = np.abs(diff-(b.p-a.p)).mean()
    return result


def simulate(task):
    cfg, world, rep = task
    s = seeds(cfg, world, rep)
    query = generate(world, cfg["queries"], s[0], segment="high" if world == "credit" else "standard")
    train = [generate(world, cfg["train"][world], seed,
                      n_high=cfg["n_high"] if world == "credit" else 0) for seed in s[1:3]]
    orders = [np.random.default_rng(s[3+i]).permutation(len(t.y)) for i, t in enumerate(train)]
    rows = []
    for amount in cfg["noise"]:
        metrics, contributions = [], []
        for i, t in enumerate(train):
            y = corrupt(t.y, orders[i], amount)
            model = engines.fit("catboost", t.X, y, s[5+i], iterations=cfg["iterations"])
            v, n = paths(model, t.X, query.X)
            contributions.append(v)
            metrics.append(observations(world, query, model, v, n))
        mean = {k: float((metrics[0][k]+metrics[1][k])/2) for k in metrics[0]}
        rows.append(dict(world=world, replicate=rep, noise=amount, **mean,
                         **stability(*contributions), **({} if world == "credit" else {"response_mae": None})))
    return rows


def interval(value, draws):
    lo, hi = np.quantile(draws, [.025, .975])
    return dict(mean=float(value), low=float(lo), high=float(hi))


def paired_summary(cfg, data):
    """Each field contains world x replicate cells. Paired stratified uncertainty."""
    sample = np.random.default_rng(cfg["seed"]+100).integers(
        cfg["replicates"], size=(len(cfg["worlds"]), cfg["bootstrap"], cfg["replicates"]))
    out = {}
    for key, v in data.items():
        a = np.array(v, float)
        if a.shape != (len(cfg["worlds"]), cfg["replicates"]):
            raise ValueError("Incorrect paired array")
        fields, means = {}, []
        for world, row, idx in zip(cfg["worlds"], a, sample, strict=True):
            if np.isnan(row).all():
                continue
            if not np.isfinite(row).all():
                raise ValueError(f"Incomplete results for {world}")
            means.append(row[idx].mean(axis=-1))
            fields[world] = interval(row.mean(), means[-1])
        if len(means) == len(cfg["worlds"]):
            fields["all"] = interval(a.mean(), np.mean(means, axis=0))
        out[key] = fields
    return out


def summarize(cfg, rows):
    design = [(w, r, a) for w in cfg["worlds"] for r in range(cfg["replicates"]) for a in cfg["noise"]]
    if [(r["world"], r["replicate"], r["noise"]) for r in rows] != design:
        raise ValueError("Incomplete simulation design")
    cols = list(rows[0])[3:]
    data = {field: np.array([r[field] for r in rows], float).reshape(
        len(cfg["worlds"]), cfg["replicates"], len(cfg["noise"])) for field in cols}
    means, changes = {}, {}
    for i, dose in enumerate(cfg["noise"]):
        means[str(dose)] = paired_summary(cfg, {k: v[:, :, i] for k, v in data.items()})
        if i:
            changes[str(dose)] = paired_summary(cfg, {k: v[:, :, i]-v[:, :, 0] for k, v in data.items()})
    primary = changes[str(cfg["contrast"])]["C"]["all"]
    decision = "increase" if primary["low"] > 0 else ("decrease" if primary["high"] < 0 else "unclear")
    return dict(primary=primary, decision=decision, levels=means, paired=changes)


def plan(identifier):
    cfg_path = Path("experiments") / f"{identifier}.json"
    cfg = load(cfg_path)
    if cfg["id"] != identifier or identifier not in ("007", "008", "009"):
        raise ValueError("Protocol mismatch")
    modules = ["cli", "noise", "paths", "worlds", "engines", "features"]
    if identifier != "008":
        modules.append("noise"+identifier)
    inputs = [cfg_path, Path(f"research/protocols/{identifier}.md"), Path("pyproject.toml"),
              Path("env/transfer/pyproject.toml"), Path("env/transfer/uv.lock")]
    inputs.extend(Path("src/boostpaths") / f"{m}.py" for m in modules)
    hashes = {p.as_posix(): sha(p) for p in inputs}
    return cfg, dict(inputs=hashes, protocol_sha256=sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest())


def check(identifier, out):
    cfg, basis = plan(identifier)
    snapshot = load(out / "protocol.lock.json")
    if any(snapshot[k] != v for k, v in basis.items()):
        raise ValueError("Protocol inputs changed, use a fresh directory")
    return cfg, basis


def freeze(identifier, out):
    _, basis = plan(identifier)
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        raise ValueError("Choose an empty directory")
    dump(out / "protocol.lock.json", dict(frozen_utc=now(), **basis))
    print("Frozen", out, basis["protocol_sha256"], flush=True)


def table(rows):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def calculate(identifier, out, jobs, verify):
    cfg, basis = check(identifier, out)
    if jobs < 1:
        raise ValueError("jobs must be positive")
    if not verify and any(f.name != "protocol.lock.json" for f in out.iterdir()):
        raise ValueError("Choose a fresh frozen directory")
    module = import_module(".noise"+("" if identifier == "008" else identifier), __package__)
    started = now()
    tasks = [(cfg, world, rep) for world in cfg["worlds"] for rep in range(cfg["replicates"])]
    rows = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, batch in enumerate(pool.map(module.simulate, tasks), 1):
            rows.extend(batch)
            if i % cfg["replicates"] == 0:
                print(identifier, i, "/", len(tasks), flush=True)
    check(identifier, out)
    summary = module.summarize(cfg, rows)
    data = table(rows)
    evidence = dict(id=identifier, protocol_sha256=basis["protocol_sha256"],
                    protocol_lock_sha256=sha(out / "protocol.lock.json"),
                    metrics_sha256=sha256(data).hexdigest(), rows=len(rows), outcome=summary)
    manifest, dest = out / "manifest.json", out / "metrics.csv"
    if verify:
        doc = load(manifest)
        if dest.read_bytes() != data or any(doc[k] != v for k, v in evidence.items()):
            raise ValueError("Recomputed results differ")
        print("Verified", out, evidence["metrics_sha256"])
    else:
        dest.write_bytes(data)
        versions = {k: metadata.version(k) for k in ("catboost", "numpy", "scipy", "scikit-learn")}
        dump(manifest, dict(started_utc=started, finished_utc=now(), python=sys.version,
                            versions=versions, **evidence))
        print("Complete", out, summary["primary"])


def main():
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "run", "verify"])
    parser.add_argument("id", choices=["007", "008", "009"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    out = args.out or Path("results") / args.id
    if args.action == "freeze":
        freeze(args.id, out)
    else:
        calculate(args.id, out, args.jobs, args.action == "verify")


if __name__ == "__main__":
    main()
