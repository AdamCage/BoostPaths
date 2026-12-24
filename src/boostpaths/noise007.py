"""Fixed-size analysis using paired prefixes of standard boosters."""
import numpy as np

from . import engines
from .noise import complexity, divide, interval, loss, paths, seeds
from .worlds import generate


FIELDS = ("A", "B", "C", "D", "C_rel")
ADJUSTMENTS = {
    "size": ("gap", ("leaves",)),
    "size_train": ("gap", ("leaves", "train_loss")),
    "size_empirical": ("observed_gap", ("leaves",)),
    "size_train_empirical": ("observed_gap", ("leaves", "train_loss")),
    "size_train_energy": ("gap", ("leaves", "train_loss", "energy")),
}


def simulate(task):
    cfg, world, rep = task
    s = seeds(cfg, world, rep)
    high = cfg["n_high"] if world == "credit" else 0
    train = generate(world, cfg["train"][world], s[0], n_high=high)
    query = generate(world, cfg["queries"], s[1], n_high=high)
    model = engines.fit("catboost", train.X, train.y, s[2], iterations=max(cfg["prefixes"]))
    v, n = paths(model, train.X, train.X)
    w, _ = paths(model, train.X, query.X)
    leaves = model.get_tree_leaf_counts()
    rows = []
    for t in cfg["prefixes"]:
        raw = v[:, :t].cumsum(1)[:, -1]
        forecast = w[:, :t].cumsum(1)[:, -1]
        train_loss = loss(raw, train.y).mean()
        test_loss = loss(forecast, query.y).mean()
        risk = loss(forecast, query.p).mean()
        metrics = {k: a.mean() for k, a in complexity(v[:, :t], n[:, :t]).items()}
        rows.append(dict(world=world, replicate=rep, trees=t, leaves=int(leaves[:t].sum()),
                         train_loss=train_loss, test_loss=test_loss, risk=risk,
                         gap=risk-train_loss, observed_gap=test_loss-train_loss, **metrics))
    return rows


def _residual(y, axes):
    y = y-y.mean(axis=-1, keepdims=True)
    for x in axes:
        y -= (x*y).sum(axis=-1, keepdims=True)*x
    return y


def _norm(y):
    return np.sqrt((y*y).sum(axis=-1, keepdims=True))


def partial(x, y, controls):
    """Residual Pearson r in each row. Omit collinear controls."""
    axes = []
    for z in controls:
        v = _residual(z, axes)
        norm = _norm(v)
        axes.append(divide(v, np.where(norm > 1e-12, norm, 0.)))
    u, v = _residual(x, axes), _residual(y, axes)
    den = _norm(u)*_norm(v)
    if np.any(den <= 0):
        raise ValueError("Constant residual response")
    return (u*v).sum(axis=-1)/den[..., 0]


def summarize(cfg, rows):
    design = [(w, r, t) for w in cfg["worlds"] for r in range(cfg["replicates"]) for t in cfg["prefixes"]]
    if [(r["world"], r["replicate"], r["trees"]) for r in rows] != design:
        raise ValueError("Incomplete fixed-size design")
    rng = np.random.default_rng(cfg["seed"]+100)
    R = cfg["replicates"]
    indices = {w: np.vstack([np.arange(R), rng.integers(R, size=(cfg["bootstrap"], R))])
               for w in cfg["worlds"]}
    estimates, levels = {}, {}
    for t in cfg["prefixes"]:
        cells, means = {}, {}
        for world, idx in indices.items():
            same = [r for r in rows if r["trees"] == t and r["world"] == world]
            matrix = {c: np.asarray([r[c] for r in same], float) for c in list(rows[0])[3:]}
            cells[world] = {k: a[idx] for k, a in matrix.items()}
            means[world] = {k: float(a.mean()) for k, a in matrix.items()}
        levels[str(t)] = means
        results = {}
        for mode, (target, controls) in ADJUSTMENTS.items():
            results[mode] = {}
            for field in FIELDS:
                values = {w: partial(x[field], x[target], [x[c] for c in controls]) for w, x in cells.items()}
                values["all"] = np.mean(list(values.values()), axis=0)
                results[mode][field] = {w: interval(r[0], r[1:]) for w, r in values.items()}
        estimates[str(t)] = results
    primary = estimates[str(cfg["primary_prefix"])]["size_train"]["C"]["all"]
    decision = "positive" if primary["low"] > 0 else ("negative" if primary["high"] < 0 else "unclear")
    return dict(primary=primary, decision=decision, levels=levels, estimates=estimates)
