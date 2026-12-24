"""Distinguish net beneficial and harmful correction steps on independent queries."""
import numpy as np
from scipy.special import expit
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score

from . import engines
from .noise import complexity, corrupt, loss, paired_summary, paths, seeds
from .worlds import generate


TARGETS = ("clean", "noisy", "new_harm")
METHODS = ("score", "control", "path")


def changes(v, p):
    raw = np.column_stack((np.zeros(len(v)), v.cumsum(1)))
    delta = np.diff(loss(raw, p[:, None]), axis=1)
    turn = np.column_stack((np.zeros(len(v), bool), v[:, :-1]*v[:, 1:] < 0))
    net = np.where(turn, delta, 0).sum(axis=1)
    other = np.where(turn, 0, delta).sum(axis=1)
    np.testing.assert_allclose(net+other, loss(raw[:, -1], p)-np.log(2.), atol=1e-12, rtol=0)
    return dict(net=net, other=other, turn=turn, delta=delta)


def design(v, counts):
    """No p, y, independent history or clean reference available here."""
    m = complexity(v, counts)
    z = v.cumsum(1)[:, -1]
    turns = np.sum(v[:, :-1]*v[:, 1:] < 0, axis=1)
    score = np.column_stack((z, np.abs(z), expit(z)))
    control = np.column_stack((score, m["energy"], turns, counts.min(1), counts.mean(1),
                               (1/np.sqrt(1.+counts)).mean(1)))
    path = np.column_stack((control, m["A"], m["B"], m["C"], m["D"], m["C_rel"]))
    return dict(score=score, control=control, path=path)


def _pair(cfg, world, s):
    tol = cfg["tolerance"]
    train = generate(world, cfg["train"][world], s[0], n_high=cfg["n_high"] if world == "credit" else 0)
    query = generate(world, cfg["queries"], s[1], segment="high" if world == "credit" else "standard")
    order = np.random.default_rng(s[2]).permutation(len(train.y))
    dirty = corrupt(train.y, order, cfg["noise"])
    flip = train.y != dirty
    features, targets, flips, stats = {}, {}, {}, {}
    for key, labels in (("clean", train.y), ("noisy", dirty)):
        model = engines.fit("catboost", train.X, labels, s[3], iterations=cfg["iterations"])
        v, counts = paths(model, train.X, query.X)
        flips[key], _ = paths(model, train.X, train.X[flip])
        metrics = changes(v, query.p)
        J = metrics["net"]
        turns = metrics["turn"]
        features[key] = design(v, counts)
        targets[key] = (J > tol).astype(int)-(J < -tol).astype(int)
        stats.update({f"{key}_{name}": val for name, val in {
            "mean_j": J.mean(), "remaining": metrics["other"].mean(),
            "benefit": (J < -tol).mean(), "harm": (J > tol).mean(),
            "turns": turns.sum(1).mean(),
            "harmful_turns": (metrics["delta"][turns] > tol).mean(),
        }.items()})
    conflict = ((changes(flips["noisy"], dirty[flip])["net"] < -tol)
                & (changes(flips["noisy"], train.p[flip])["net"] > tol))
    stats["flip_conflict"] = conflict.mean()
    former, current = [flips[k].cumsum(1)[:, -1] for k in ("clean", "noisy")]
    stats["flip_fit"] = ((loss(current, dirty[flip])-loss(former, dirty[flip]) < -tol)
                         & (loss(current, train.p[flip])-loss(former, train.p[flip]) > tol)).mean()
    new_harm = (targets["clean"] < 0) & (targets["noisy"] > 0)
    stats["became_harmful"] = new_harm.mean()
    stats["became_helpful"] = ((targets["clean"] > 0) & (targets["noisy"] < 0)).mean()
    targets["new_harm"] = np.where(new_harm, 1, -1)
    features["new_harm"] = features["noisy"]
    return features, targets, stats


def simulate(task):
    cfg, world, rep = task
    xtr, ytr, _ = _pair(cfg, world, seeds(cfg, world, rep, 1))
    xte, yte, info = _pair(cfg, world, seeds(cfg, world, rep, 2))
    seed = seeds(cfg, world, rep, 3)[0]
    row = dict(world=world, replicate=rep, **info)
    for target in TARGETS:
        left, right = ytr[target] != 0, yte[target] != 0
        y, expected = ytr[target][left] > 0, yte[target][right] > 0
        if any(len(np.unique(a)) != 2 for a in (y, expected)):
            raise ValueError(f"Single class for {target}, {world}, {rep}")
        row[target+"_n_train"] = int(left.sum())
        row[target+"_n_test"] = int(right.sum())
        for method in METHODS:
            model = ExtraTreesClassifier(n_jobs=1, random_state=seed, **cfg["detector"])
            model.fit(xtr[target][method][left], y)
            prob = model.predict_proba(xte[target][method][right])[:, 1]
            row[f"{target}_auc_{method}"] = roc_auc_score(expected, prob)
            row[f"{target}_brier_{method}"] = np.mean((expected-prob)**2)
        for criterion in ("auc", "brier"):
            col = f"{target}_{criterion}"
            row[col+"_gain"] = row[col+"_path"]-row[col+"_control"]
    return [row]


def summarize(cfg, rows):
    design = [(w, r) for w in cfg["worlds"] for r in range(cfg["replicates"])]
    if [(r["world"], r["replicate"]) for r in rows] != design:
        raise ValueError("Incomplete paired histories")
    data = {field: np.array([r[field] for r in rows], float).reshape(
        len(cfg["worlds"]), cfg["replicates"]) for field in list(rows[0])[2:]}
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("Non-finite comparison")
    summary = paired_summary(cfg, data)
    primary = summary["noisy_auc_gain"]["all"]
    decision = "positive" if primary["low"] > 0 else ("negative" if primary["high"] < 0 else "unclear")
    return dict(primary=primary, decision=decision, estimates=summary)
