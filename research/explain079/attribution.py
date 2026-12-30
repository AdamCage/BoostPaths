"""079. One grouped permutation game and a separate masking experiment."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np


N_TEST = 32
BATCH = 4096
EPS = 1e-10
# Encoder column order from boostpaths.holdout_data and boostpaths.random_sources.
# A group spans precisely the columns of one source field. Binary fields stay single.
WIDTHS = {
    "adult": (1, 8, 1, 7, 14, 6, 1, 1),
    "approval": (1, 1, 1, 4, 3, 14, 9, 1, 1, 1, 1, 1, 3, 1, 1),
    "dropout": (6, 1, 17) + (1,) * 8,
    "glioma": (1, 1, 4) + (1,) * 20,
    "mammography": (1, 4, 5, 1),
    "shoppers": (1,) * 9 + (10, 3, 1),
    "taiwan": (1, 1, 7, 4) + (1,) * 19,
}


@dataclass(frozen=True)
class Design:
    groups: np.ndarray      # encoded column -> field
    background: np.ndarray  # training indices
    reserve: np.ndarray
    orders: np.ndarray      # object, background, permutation, orientation, field
    random: np.ndarray      # object, random triple, position


def make_design(task, train, sample):
    n, p = sample.shape
    widths = WIDTHS.get(task, (1,) * p)
    if sum(widths) != p or train.shape[1] != p or len(widths) < 3 or len(train) < 8:
        raise ValueError(f"Unexpected shape: {task}")
    groups = np.repeat(np.arange(len(widths)), widths)
    for j, width in enumerate(widths):
        if width > 1:
            for block in (train, sample):
                dummy = block[:, groups == j]
                if not (np.isin(dummy, [0, 1]).all() and (dummy.sum(axis=1) == 1).all()):
                    raise ValueError(f"Invalid indicator group: {task}/{j}")
    tag = int.from_bytes(sha256(task.encode()).digest()[:4], "little")
    rng = np.random.default_rng([79031, tag])
    ids = rng.choice(len(train), size=8, replace=False)
    fields = np.arange(len(widths))
    forward = rng.permuted(np.broadcast_to(fields, (n, 4, 4, len(fields))), axis=-1)
    orders = np.stack((forward, forward[..., ::-1]), axis=-2)
    random = rng.permuted(np.broadcast_to(fields, (n, 16, len(fields))), axis=-1)
    return Design(groups, ids[:4], ids[4:], orders, random[..., :3].copy())


def _predict(predict, x):
    y = np.asarray(predict(x), dtype=float)
    if y.shape != (len(x),) or not np.isfinite(y).all():
        raise ValueError("Expected finite logits, one per row")
    return y


def contributions(predict, sample, train, design):
    """Average two independent halves of forward/reverse permutations.

    Predict path endpoints once. Only intermediate coalitions are materialized
    in bounded batches. Within each path, undo the permutation of the increments.
    """
    refs = train[design.background]
    n, n_ref, repeats, orientations, g = design.orders.shape
    f = _predict(predict, sample)
    b = _predict(predict, refs)
    order = design.orders.reshape(-1, g)
    out = np.empty_like(order, dtype=float)
    steps = np.arange(1, g)[None, :, None]
    chunk = BATCH // (g - 1)
    for start in range(0, len(order), chunk):
        stop = min(start + chunk, len(order))
        pair = np.arange(start, stop) // (orientations * repeats)
        i, j = np.divmod(pair, n_ref)
        positions = order[start:stop].argsort(axis=1)
        keep = positions[:, None, design.groups] < steps
        x = np.where(keep, sample[i, None, :], refs[j, None, :])
        values = _predict(predict, x.reshape(-1, sample.shape[1])).reshape(len(i), g - 1)
        gains = np.diff(np.column_stack((b[j], values, f[i])), axis=1)
        out[start:stop] = np.take_along_axis(gains, positions, axis=1)
    halves = out.reshape(n, n_ref, 2, repeats // 2, orientations, g).mean(axis=(1, 3, 4))
    return f, b, halves


def builtin(model, sample, train, design):
    """Average signed contributions before ranking and preserve baseline logits."""
    starts = np.flatnonzero(np.r_[True, np.diff(design.groups) != 0])
    bases, effects = [], []
    for ref in train[design.background]:
        base, phi = model.explain(sample, reference=ref)
        if phi.shape != sample.shape or not np.isfinite(phi).all():
            raise ValueError("Invalid native contributions")
        bases.append(float(base))
        effects.append(np.add.reduceat(phi, starts, axis=1))
    return np.array(bases), np.mean(effects, axis=0)


def top3(phi):
    return np.argsort(-np.abs(phi), axis=1, kind="stable")[:, :3]


def deletion(predict, f, sample, train, design, phi, native=None):
    """Absolute logit changes. First 16 columns are controls, then top-3 sets."""
    choices = [design.random, top3(phi)[:, None, :]]
    if native is not None:
        choices.append(top3(native)[:, None, :])
    indices = np.concatenate(choices, axis=1)
    take = (indices[..., None] == design.groups).any(axis=2)
    background = train[design.reserve]
    x = np.where(take[:, None, :, :], background[None, :, None, :], sample[:, None, None, :])
    flat = x.reshape(-1, sample.shape[1])
    scores = np.concatenate([_predict(predict, flat[i:i+BATCH]) for i in range(0, len(flat), BATCH)])
    return np.abs(scores.reshape(x.shape[:-1]) - f[:, None, None])


def compactness(phi):
    ranked = np.sort(np.abs(phi), axis=1)[:, ::-1]
    total = np.cumsum(ranked, axis=1)
    valid = total[:, -1] > EPS
    if not valid.any():
        raise ValueError("No row with nonzero attribution mass")
    sizes = 1 + (total[valid] < 0.9 * total[valid, -1:]).sum(axis=1)
    return float(sizes.mean() / phi.shape[1]), int(valid.sum())


def stability(a, b):
    left, right = top3(a), top3(b)
    lhs = np.take_along_axis(a, left, axis=1)
    rhs = np.take_along_axis(b, right, axis=1)
    valid = (np.abs(lhs[:, -1]) > EPS) & (np.abs(rhs[:, -1]) > EPS)
    if not valid.any():
        raise ValueError("No comparable triples")
    same = left[:, :, None] == right[:, None, :]
    agree = np.sign(lhs[:, :, None]) == np.sign(rhs[:, None, :])
    overlap = same[valid].sum(axis=(1, 2)).mean() / 3
    signed = (same & agree)[valid].sum(axis=(1, 2)).mean() / 3
    return float(overlap), float(signed), int(valid.sum())


def mask_scores(changes, top_index=16):
    random = changes[..., :16]
    selected = changes[..., top_index]
    difference = selected[..., None] - random
    win = (difference > EPS) + 0.5 * (np.abs(difference) <= EPS)
    return float(win.mean()), float(selected.mean()), float(random.mean())
