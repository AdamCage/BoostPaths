"""Inputs and diagnostics for the simulated credit-limit expansion in protocol 015."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import expit, logit

from . import engines
from .features import _bag, _distance, _leaves, _ordered
from .worlds import Sample, generate, scenario

TARGETS = ("error", "response")
BLOCKS = {
    "model": ("model",),
    "amount": ("model", "amount"),
    "history": ("model", "amount", "history"),
    "leaves": ("model", "amount", "history", "leaves"),
    "bag": ("model", "amount", "history", "leaves", "bag"),
    "ordered": ("model", "amount", "history", "leaves", "bag", "ordered"),
    "permuted": ("model", "amount", "history", "leaves", "bag", "permuted"),
    "path": ("model", "leaves", "bag", "ordered"),
}
DIRECT = ("raw_amount", "rarity", "joint", "ratio", "score")
METHODS = (*BLOCKS, *DIRECT)


@dataclass(frozen=True)
class Design:
    past: Sample
    extra: Sample
    query: Sample
    anchor: Sample
    uniforms: np.ndarray
    seed: int
    shuffle: int


def design(cfg, source, rep):
    """No algorithm, mechanism or size in the seed. Different stream per role."""
    root = np.random.SeedSequence([cfg["seed"], int(source), rep])
    old, new, future, draw, model, order = map(int, root.generate_state(6))
    past = generate("credit", cfg["train"], old)
    extra = generate("credit", max(cfg["n_high"]), new, segment="high")
    query = generate("credit", cfg["queries"], future, segment="high")
    u = np.random.default_rng(draw).random(len(extra.X))
    return Design(past, extra, query, scenario(query, 25), u, model, order)


def truth(sample, sign):
    if sign not in (-1, 0, 1):
        raise ValueError("Invalid change in log odds")
    dose = np.maximum(0., sample.amount / 25. - 1.)
    return np.where(dose * sign == 0, sample.p,
                    expit(logit(sample.p) + sign * np.log(2.) * dose))


def training(plan, n, sign):
    if n < 0 or n > len(plan.uniforms):
        raise ValueError("Invalid number of additional requests")
    new_y = (plan.uniforms[:n] < truth(plan.extra, sign)[:n]).astype(np.int8)
    return (np.vstack([plan.past.X, plan.extra.X[:n]]),
            np.concatenate([plan.past.y, new_y]),
            np.concatenate([plan.past.amount, plan.extra.amount[:n]]))


def typical(past_x, query_x):
    low, high = np.quantile(past_x[:, :2], [.05, .95], axis=0)
    return ((query_x[:, :2] >= low) & (query_x[:, :2] <= high)).all(axis=1)


def neighborhood(train, amounts, query, requested):
    """Model-space features use no absolute amounts. Only historical rows are neighbors."""
    if len(train) < 5 or len(train) != len(amounts) or len(query) != len(requested):
        raise ValueError("Expected five or more aligned historical records")
    ratio_gap = np.abs(query[:, 0, None] - train[:, 0])
    amount_gap = np.abs(requested[:, None] - amounts)
    close_ratio = ratio_gap <= .05
    close_amount = amount_gap <= 2.5
    scale = np.column_stack([amounts, train[:, 0]])
    mu, sigma = scale.mean(axis=0), scale.std(axis=0)
    sigma[sigma == 0] = 1.
    tree = cKDTree((scale - mu) / sigma)
    check = (np.column_stack([requested, query[:, 0]]) - mu) / sigma
    radius = tree.query(check, k=[5], workers=1)[0][:, 0]
    base = np.column_stack([query, _distance(train, query),
                            np.partition(ratio_gap, 4, axis=1)[:, 4], close_ratio.sum(axis=1)])
    history = np.column_stack([np.partition(amount_gap, 4, axis=1)[:, 4],
                               close_amount.sum(axis=1),
                               (amounts >= requested[:, None]).sum(axis=1),
                               radius, (close_ratio & close_amount).sum(axis=1)])
    return base, history


def trace_blocks(algorithm, model, train, query, anchor, seed):
    """Paths for the original request and the same firm at the old ceiling."""
    inputs = np.vstack([query, anchor])
    path = engines.prediction_path(algorithm, model, inputs)
    raw = engines.margin(algorithm, model, inputs)
    tol = 2.e-5 if algorithm == "xgboost" else 1.e-10
    np.testing.assert_allclose(path.raw[:, -1], raw, atol=tol, rtol=0.)
    observed = engines._leaf(algorithm, model, train)
    counts = np.maximum(observed.max(axis=0), path.leaf.max(axis=0)) + 1
    support = _leaves(observed, path.leaf, counts)
    lab, ref = np.split(support, 2)
    a, b = np.split(path.leaf, 2)
    delta_support = np.column_stack([lab, ref, (a != b).mean(axis=1)])
    va, vb = np.split(path.increments, 2)
    fa, fb = np.split(raw, 2)
    order = np.random.default_rng(seed).permutation(va.shape[1])

    def summary(v, last, bias, leaves):
        np.testing.assert_allclose(bias + v.sum(axis=1), last, atol=2 * tol, rtol=0.)
        return {"leaves": leaves, "bag": _bag(v),
                "ordered": _ordered(v, bias, last)[1],
                "permuted": _ordered(v[:, order], bias, last)[1]}

    blocks = {"error": summary(va, fa, path.bias, lab),
              "response": summary(va - vb, fa - fb, 0., delta_support)}
    return expit(fa), expit(fb), blocks


def panel(cfg, algorithm, plan, n, sign):
    train, labels, amounts = training(plan, n, sign)
    model = engines.fit(algorithm, train, labels, plan.seed, iterations=cfg["iterations"])
    x, requested = plan.query.X, plan.query.amount
    q, q25, blocks = trace_blocks(algorithm, model, train, x, plan.anchor.X, plan.shuffle)
    base, hist = neighborhood(train, amounts, x, requested)
    blocks["error"]["model"] = np.column_stack([base, q])
    blocks["response"]["model"] = np.column_stack([base, q, q25, q-q25])
    for features in blocks.values():
        features.update(amount=requested[:, None], history=hist)
    direct = {"raw_amount": requested, "rarity": hist[:, 0], "joint": hist[:, 3],
              "ratio": x[:, 0], "score": q}
    # Ground truth is evaluated only after constructing every diagnostic feature.
    p, p25 = truth(plan.query, sign), plan.anchor.p
    targets = {"error": np.abs(q-p), "response": np.abs((q-q25)-(p-p25))}
    evidence = np.column_stack([q, q25, p, p25, requested, x[:, :2], hist,
                                typical(plan.past.X, x)])
    return blocks, targets, direct, evidence
