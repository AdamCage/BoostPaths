"""Two consecutive ceiling changes. Fit diagnostics from observed binary outcomes only."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesRegressor

from . import engines, exposure, worlds
from .features import _distance

BASE = ("model", "scaled", "context")
PATH = BASE + ("leaves", "bag")
FIELDS = {
    "model": ("model",),
    "raw": ("model", "raw"),
    "scaled": ("model", "scaled"),
    "context": BASE,
    "leaves": BASE + ("leaves",),
    "bag": PATH,
    "ordered": PATH + ("ordered",),
    "permuted": PATH + ("permuted",),
    "naive": BASE,
}
DIRECT = ("ratio", "score", "step", "amount")
METHODS = (*FIELDS, *DIRECT)


@dataclass(frozen=True)
class Requests:
    """Information present at scoring time, excluding both outcome and simulator probability."""
    x: np.ndarray
    amount: np.ndarray
    revenue: np.ndarray


@dataclass(frozen=True)
class Labeled:
    x: np.ndarray
    y: np.ndarray


@dataclass(frozen=True)
class Archive:
    """Common history through the second ceiling, before any 25–50m outcomes."""
    initial: Labeled
    source: Requests
    source_y: np.ndarray
    recent: Labeled
    early: Requests
    future: Requests


@dataclass(frozen=True)
class Seeds:
    initial: int
    current: int
    initial_permutation: int
    current_permutation: int
    learner: int


@dataclass(frozen=True)
class Features:
    q: np.ndarray
    fields: dict
    rules: dict


def seeds(cfg, rep):
    # The same seeds across worlds and engines keep comparisons paired.
    return Seeds(*map(int, np.random.SeedSequence([cfg["seed"], rep, 9]).generate_state(5)))


def requests(cfg, rep, stage, *, size_factor=1.):
    """Stage 0 = base, 1/2 = historical early/later, 3/4 = current early/later."""
    floor, middle, high = cfg["ceilings"]
    low, cap, n = ((1., floor, cfg["window"]), (floor, middle, cfg["early"]),
                   (floor, middle, cfg["matured"]), (middle, high, cfg["early"]),
                   (middle, high, cfg["queries"]))[stage]
    raw, size = np.random.SeedSequence([cfg["seed"], rep, stage]).spawn(2)
    base = worlds.generate("credit", n, int(raw.generate_state(1)[0]))
    amount = cap - (cap-low) * np.random.default_rng(size).random(n)
    revenue = base.revenue * size_factor
    x = base.X.copy()
    worlds._ratios(x, amount, revenue, base.debt * size_factor)
    return Requests(x, amount, revenue)


def probability(inputs, signs):
    """For generating Bernoulli observations or evaluating a completed ranking only."""
    a, b = signs
    first = np.clip(inputs.amount / 12.5 - 1., 0., 1.)
    second = np.clip(inputs.amount / 25. - 1., 0., 1.)
    base = worlds._probability("credit", inputs.x)
    return expit(logit(base) + np.log(2.) * (a*first + b*second))


def outcomes(cfg, rep, stage, inputs, signs):
    draw = np.random.default_rng([cfg["seed"], rep, stage, 33]).random(len(inputs.x))
    return (draw < probability(inputs, signs)).astype(np.int8)


def append(history, new, y):
    return Labeled(np.vstack([history.x, new.x]), np.r_[history.y, y])


def archive(cfg, rep, first, *, size_factor=1.):
    old, warm, source = [requests(cfg, rep, i) for i in range(3)]
    y0, y1, y2 = [outcomes(cfg, rep, i, r, (first, 0))
                  for i, r in enumerate((old, warm, source))]
    initial = append(Labeled(old.x, y0), warm, y1)
    history = append(initial, source, y2)
    window = cfg["window"]
    recent = Labeled(history.x[-window:], history.y[-window:])
    return Archive(initial, source, y2, recent,
                   requests(cfg, rep, 3, size_factor=size_factor),
                   requests(cfg, rep, 4, size_factor=size_factor))


def fit_booster(cfg, algorithm, history, seed):
    return engines.fit(algorithm, history.x, history.y, seed, iterations=cfg["iterations"])


def inputs_for(algorithm, booster, train_x, query, cap, permutation):
    """Identical extraction in both periods. Never accepts outcomes or simulation parameters."""
    x, amount, revenue = query.x, query.amount, query.revenue
    if len(train_x) < 5 or len(x) != len(revenue) or np.any(revenue <= 0):
        raise ValueError("Invalid training or query data")
    anchor = x.copy()
    anchor[:, 0] = cap / revenue
    anchor[:, 1] = x[:, 2] + anchor[:, 0]
    q, q0, traces = exposure.trace_blocks(algorithm, booster, train_x, x, anchor, permutation)
    # Only the actual request path is used. The scenario contributes its endpoint only.
    v = traces["error"]
    gap = abs(x[:, 0, None] - train_x[:, 0])
    model = np.column_stack([x, _distance(train_x, x),
                             np.partition(gap, 4, axis=1)[:, 4], (gap <= .05).sum(axis=1), q])
    step = (amount-cap)/revenue
    context = np.column_stack([revenue/cap, anchor[:, 0], step, q0, q-q0])
    fields = dict(model=model, raw=amount[:, None], scaled=(amount/cap)[:, None],
                  context=context, **v)
    return Features(q, fields, dict(ratio=x[:, 0], score=q, step=step, amount=amount))


def historical_features(cfg, algorithm, data, rng):
    booster = fit_booster(cfg, algorithm, data.initial, rng.initial)
    return inputs_for(algorithm, booster, data.initial.x, data.source,
                      cfg["ceilings"][0], rng.initial_permutation)


def current_features(cfg, algorithm, data, rng, early_y=None):
    """Without early outcomes, also score the first nine before they can become training rows."""
    history = data.recent
    if early_y is not None:
        history = append(history, data.early, early_y)
    booster = fit_booster(cfg, algorithm, history, rng.current)

    def evaluate(query):
        return inputs_for(algorithm, booster, history.x, query,
                          cfg["ceilings"][1], rng.current_permutation)

    return evaluate(data.future), evaluate(data.early) if early_y is None else None


def matrix(features, name):
    return np.column_stack([features.fields[field] for field in FIELDS[name]])


def fit_diagnostics(settings, seed, source, observed, methods=tuple(FIELDS)):
    """Learn a signed residual, except for the absolute observed-error control."""
    y = np.asarray(observed)
    if y.ndim != 1 or not len(y) or len(y) > len(source.q) or not np.isin(y, [0, 1]).all():
        raise ValueError("Only a nonempty prefix of observed binary outcomes is supported")
    residual = y - source.q[:len(y)]
    fitted = {}
    for method in methods:
        target = np.abs(residual) if method == "naive" else residual
        model = ExtraTreesRegressor(**settings, random_state=seed, n_jobs=1)
        fitted[method] = model.fit(matrix(source, method)[:len(y)], target)
    return fitted


def predict(fitted, features):
    signed = {name: model.predict(matrix(features, name)) for name, model in fitted.items()}
    return {**{k: np.abs(v) for k, v in signed.items()}, **features.rules}, signed


def ranking(truth, forecasts, methods=METHODS):
    values = np.stack([truth, *(forecasts[m] for m in methods)])
    if not np.isfinite(values).all() or len(truth) > np.iinfo(np.uint16).max:
        raise ValueError("Invalid ranking")
    return np.argsort(-values, kind="stable", axis=1).astype(np.uint16)


def hits(orders, mask, methods=METHODS):
    n = int(mask.sum())
    k = n // 10
    if k < 1:
        raise ValueError("No requests to review")
    top = orders[mask[orders]].reshape(len(orders), n)[:, :k]
    counts = np.isin(top[1:], top[0]).sum(axis=1)
    return dict(k=k, **dict(zip(methods, map(int, counts), strict=True)))


def batches(orders, methods=METHODS):
    k = orders.shape[1] // 9
    choices = np.argsort(orders, axis=1)[:, :k*9].reshape(len(orders), k, 9).argmin(axis=2)
    counts = (choices[1:] == choices[0]).sum(axis=1)
    return dict(k=k, **dict(zip(methods, map(int, counts), strict=True)))
