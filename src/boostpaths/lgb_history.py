"""Experiments 024–025. Fit once per profile and choose prefixes on validation only."""

import argparse
import csv
import hashlib
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.special import expit

from . import cohorts, worlds
from .metrics import paired

SOURCES = worlds.WORLDS + cohorts.DATASETS
PREFIXES = (20, 40, 80, 120)
STRENGTHS = (0., .5, 2.)


@dataclass(frozen=True)
class Profile:
    eta: float
    leaves: int
    minimum: int
    l2: float
    l1: float
    gain: float
    strength: float


def grid(method):
    base = product((.05, .12), ((7, 25), (15, 10)), (1., 5.))
    if method == "standard":
        last = ((0., 0., 0.), (.5, 0., 0.), (0., .2, 0.))
    else:
        last = tuple((0., 0., k) for k in STRENGTHS)
    return [Profile(eta, *shape, l2, *tail) for eta, shape, l2 in base for tail in last]


def loss(y, logits):
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite logits")
    value = np.mean(np.logaddexp(0., logits) - y * logits)
    if not np.isfinite(value):
        raise ValueError("Nonfinite Log Loss")
    return float(value)


def objective(eta, strength, transform=None):
    """Create one isolated closure per fit. LightGBM may reuse its logits buffer."""
    previous = None

    def coefficients(logits, data):
        nonlocal previous
        p = expit(logits)
        g, h = p - data.get_label(), p * (1 - p)
        if previous is not None and strength:
            step = logits - previous
            center = step if transform is None else transform(step)
            g -= strength * center
            h += eta * strength
        previous = logits.copy()
        return g, h

    return coefficients


def fit(X, y, profile, seed, method, transform=None):
    target = ("binary" if method == "standard" else
              objective(profile.eta, profile.strength, transform))
    params = dict(objective=target, learning_rate=profile.eta,
                  num_leaves=profile.leaves, min_data_in_leaf=profile.minimum,
                  lambda_l1=profile.l1, lambda_l2=profile.l2, min_gain_to_split=profile.gain,
                  min_sum_hessian_in_leaf=.001, boost_from_average=False, max_bin=63,
                  force_col_wise=True, deterministic=True, num_threads=1, seed=seed + 2,
                  verbosity=-1)
    return lgb.train(params, lgb.Dataset(X, y), num_boost_round=max(PREFIXES),
                     keep_training_booster=True)


def predict(model, X, rounds):
    return model.predict(X, raw_score=True, num_iteration=rounds, num_threads=1)


def diagnostics(model, X, y, rounds):
    """Recover the actual train path from tree dumps and row-level leaf indices."""
    trees = model.dump_model(num_iteration=rounds)["tree_info"]
    leaf_ids = model.predict(X, pred_leaf=True, num_iteration=rounds, num_threads=1)
    leaf_ids = leaf_ids.reshape(len(X), len(trees))
    sizes, depths = [], []
    opposed, increases, curvature = 0, 0, 0.
    z = np.zeros(len(y))
    before = loss(y, z)
    for t, tree in enumerate(trees):
        ids = leaf_ids[:, t]
        count = tree["num_leaves"]
        weights = np.empty(count)
        depth = np.empty(count, int)

        def walk(node, level):
            if "leaf_value" in node:
                # LightGBM omits leaf_index in its one-leaf constant tree.
                idx = node.get("leaf_index", 0)
                weights[idx], depth[idx] = node["leaf_value"], level
            else:
                walk(node["left_child"], level + 1)
                walk(node["right_child"], level + 1)

        walk(tree["tree_structure"], 0)
        sizes.extend(np.bincount(ids, minlength=count))
        depths.extend(depth)
        grad = np.bincount(ids, weights=expit(z) - y, minlength=count)
        opposed += int(np.sum(grad * weights > 1e-12))
        step = weights[ids]
        if t:
            curvature += float(np.mean((step - last) ** 2))
        z += step
        last = step
        after = loss(y, z)
        increases += int(after - before > 1e-12)
        before = after
    np.testing.assert_allclose(z, predict(model, X, rounds), rtol=0., atol=1e-10)
    return dict(trees=len(trees), total_leaves=len(sizes), train_loss=before, C=curvature,
                opposed=opposed/len(sizes), increases=increases/len(trees),
                depth_hist=np.bincount(depths).tolist(), size_hist=np.bincount(sizes).tolist())


def panels(stage):
    for i, source in enumerate(SOURCES):
        for r in range(24 if source in worlds.WORLDS else 8):
            yield source, r, int(stage) * 1_000_000 + 1000 * i + 10 * r


def sample(source, seed):
    if source in worlds.WORLDS:
        train = worlds.generate(source, 700, seed)
        test = worlds.generate(source, 1024, seed + 1)
        return train.X, train.y, test.X, test.y, test.p
    X, y = cohorts.load(source)
    idx = np.random.default_rng(seed).permutation(len(y))[:850]
    return X[idx[:700]], y[idx[:700]], X[idx[700:]], y[idx[700:]], None


class History:
    stage = "024"
    methods = ("standard", "history")
    comparisons = (("history", "standard"),)
    files = ("src/boostpaths/lgb_history.py", "research/protocols/024.md")

    @staticmethod
    def center(method, seed):
        if method not in ("standard", "history"):
            raise ValueError(method)
        return None

    @staticmethod
    def picks(errors):
        # C-order argmin breaks ties by first profile then first prefix.
        return {name: (name, *map(int, np.unravel_index(values.argmin(), values.shape)))
                for name, values in errors.items()}


def tune(study, X, y, seed):
    """Return all validation losses and the requested models. No test inputs."""
    models, errors, reference, parity = {}, {}, {}, 0.
    for method in study.methods:
        values = np.empty((len(grid(method)), len(PREFIXES)))
        for i, profile in enumerate(grid(method)):
            if not profile.strength and method not in History.methods:
                models[method, i] = models["history", i]
                values[i] = errors["history"][i]
                continue
            model = fit(X[:550], y[:550], profile, seed, method, study.center(method, seed))
            models[method, i] = model
            for j, rounds in enumerate(PREFIXES):
                z = predict(model, X[550:], rounds)
                values[i, j] = loss(y[550:], z)
                if method == "standard" and not profile.l1 and not profile.gain:
                    reference[i, j] = z
                elif method == "history" and not profile.strength:
                    parity = max(parity, float(np.max(np.abs(z - reference[i, j]))))
        errors[method] = values
    picks = study.picks(errors)
    chosen = {key: (models[method, i], PREFIXES[j]) for key, (method, i, j) in picks.items()}
    return errors, chosen, parity


def train_panel(args):
    study, (source, _, seed) = args
    X, y, X_test, _, _ = sample(source, seed)
    errors, chosen, parity = tune(study, X, y, seed)
    logits, details = [], []
    for model, rounds in chosen.values():
        logits.append(predict(model, X_test, rounds))
        details.append(diagnostics(model, X[:550], y[:550], rounds))
    return np.stack(list(errors.values())), np.stack(logits), details, parity


def summarize(study, rows):
    """Resample histories within fixed worlds. Never pool UCI splits as independent."""
    report = {}
    for a, b in study.comparisons:
        values = {}
        for field in ("log_loss", "expected_loss"):
            deltas = {}
            for source in SOURCES if field == "log_loss" else worlds.WORLDS:
                left = [r[field] for r in rows if r["source"] == source and r["arm"] == a]
                right = [r[field] for r in rows if r["source"] == source and r["arm"] == b]
                deltas[source] = np.subtract(left, right)
            sims = paired([deltas[s] for s in worlds.WORLDS], int(study.stage)*1000+1, 10000)
            means = {s: float(d.mean()) for s, d in deltas.items()}
            values[field] = dict(simulations=sims, by_source=means)
            if field == "log_loss":
                values[field]["tables"] = float(np.mean([means[s] for s in cohorts.DATASETS]))
        report[f"{a} minus {b}"] = values
    return report


def json_bytes(data):
    return (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()


def recover(study, out, *, checking):
    """Reconstruct selection and test contrasts from validation losses and logits."""
    import io

    rows = []
    details = json.loads((out / "diagnostics.json").read_bytes())
    with np.load(out / "scores.npz", allow_pickle=False) as scores:
        keys = [f"{s}-{r}" for s, r, _ in panels(study.stage)]
        if list(details) != keys or scores.files != [k + t for k in keys for t in ("-val", "-test")]:
            raise ValueError("Incomplete panel archive")
        for source, r, seed in panels(study.stage):
            key = f"{source}-{r}"
            _, _, _, y, p = sample(source, seed)
            validation = scores[key + "-val"]
            if (validation.shape != (len(study.methods), 24, 4)
                    or not np.isfinite(validation).all() or np.any(validation < 0)):
                raise ValueError(f"Bad validation losses in {key}")
            errors = dict(zip(study.methods, validation, strict=True))
            chosen = study.picks(errors)
            logits = scores[key + "-test"]
            if logits.shape != (len(chosen), len(y)) or not np.isfinite(logits).all():
                raise ValueError(f"Bad predictions in {key}")
            for (arm, (method, i, j)), z, d in zip(
                    chosen.items(), logits, details[key]["models"], strict=True):
                if (not 0 < d["trees"] <= PREFIXES[j]
                        or sum(d["size_hist"]) != d["total_leaves"]
                        or sum(d["depth_hist"]) != d["total_leaves"]
                        or sum(n*c for n, c in enumerate(d["size_hist"])) != 550*d["trees"]):
                    raise ValueError(f"Bad tree diagnostics in {key}")
                rows.append(dict(source=source, replicate=r, seed=seed, arm=arm, method=method,
                                 profile=i, rounds=PREFIXES[j], **asdict(grid(method)[i]),
                                 val_loss=float(errors[method][i, j]), log_loss=loss(y, z),
                                 expected_loss=loss(p, z) if p is not None else None,
                                 **{k: v for k, v in d.items() if not k.endswith("_hist")}))
    report = summarize(study, rows)
    report["max_zero_validation_logit_error"] = max(d["parity"] for d in details.values())
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    for file, data in (("metrics.csv", stream.getvalue().encode()), ("summary.json", json_bytes(report))):
        if checking:
            if (out / file).read_bytes() != data:
                raise ValueError(f"Inconsistent {file}")
        else:
            (out / file).write_bytes(data)
    return report


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inputs(study):
    files = ("env/regularization/uv.lock", "env/regularization/pyproject.toml",
             "experiments/003.json", "src/boostpaths/public.py", "src/boostpaths/cohorts.py",
             "src/boostpaths/worlds.py", "src/boostpaths/metrics.py", *study.files)
    return {f: digest(f) for f in files}


def run(study, out, workers):
    if lgb.__version__ != "4.7.0":
        raise ValueError("Use env/regularization with LightGBM 4.7.0")
    out.mkdir(parents=True, exist_ok=False)
    lock = dict(frozen_utc=datetime.now(timezone.utc).isoformat(), inputs=inputs(study))
    (out / "protocol.lock.json").write_bytes(json_bytes(lock))
    jobs = [(study, panel) for panel in panels(study.stage)]
    scores, details = {}, {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for (_, (s, r, _)), result in zip(jobs, pool.map(train_panel, jobs), strict=True):
            key = f"{s}-{r}"
            scores[key + "-val"], scores[key + "-test"], diagnostics_, parity = result
            details[key] = dict(parity=parity, models=diagnostics_)
            if not r:
                print(study.stage, s, flush=True)
    np.savez_compressed(out / "scores.npz", **scores)
    (out / "diagnostics.json").write_text(
        "{\n" + ",\n".join(f'"{key}": {json.dumps(value, allow_nan=False)}'
                         for key, value in details.items()) + "\n}\n",
        encoding="utf-8", newline="\n")
    recover(study, out, checking=False)
    manifest = dict(stage=study.stage, python=platform.python_version(), numpy=np.__version__,
                    lightgbm=lgb.__version__, workers=workers, methods=study.methods,
                    artifacts={p.name: digest(p) for p in sorted(out.iterdir())})
    (out / "manifest.json").write_bytes(json_bytes(manifest))


def verify(study, out):
    lock = json.loads((out / "protocol.lock.json").read_bytes())
    if lock["inputs"] != inputs(study):
        raise ValueError("Inputs changed since training")
    manifest = json.loads((out / "manifest.json").read_bytes())
    files = ("protocol.lock.json", "scores.npz", "diagnostics.json", "metrics.csv", "summary.json")
    if (manifest["stage"] != study.stage or manifest["methods"] != list(study.methods)
            or manifest["artifacts"] != {f: digest(out / f) for f in files}):
        raise ValueError("Inconsistent manifest")
    return recover(study, out, checking=True)


def main(study):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("--out", type=Path, default=Path("results") / study.stage)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.action == "run":
        run(study, args.out, args.workers)
    print(json.dumps(verify(study, args.out), indent=2))


if __name__ == "__main__":
    main(History)
