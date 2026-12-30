"""Exact six-player replacement games for the common logit diagnostic in 234."""
from math import comb

import numpy as np

from research.joint115.run import digest


ROWS, REFS, PLAYERS = 32, 4, 6


def _check(array, shape):
    values = np.asarray(array, dtype=np.float64)
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"Expected finite values of shape {shape}")
    return values


def _shapley(scores):
    """Last axis indexes subsets by bit mask. Sum differences before averaging references."""
    if scores.shape[-1] != 1 << PLAYERS:
        raise ValueError("Expected the complete six-player game")
    out = np.empty((*scores.shape[:-1], PLAYERS), dtype=np.float64)
    for j in range(PLAYERS):
        bit = 1 << j
        absent = [i for i in range(1 << PLAYERS) if not i & bit]
        w = [1. / (PLAYERS * comb(PLAYERS - 1, i.bit_count())) for i in absent]
        increments = scores[..., np.asarray(absent) + bit] - scores[..., absent]
        out[..., j] = np.sum(increments * w, axis=-1)
    return out


def _game(fn, grid, sample, refs):
    scores = _check(fn(grid), (len(grid),)).reshape(REFS, ROWS, 1 << PLAYERS)
    baseline = _check(fn(refs), (REFS,))
    raw = _check(fn(sample), (ROWS,))
    if (np.max(np.abs(scores[..., 0] - baseline[:, None])) > 1e-8
            or np.max(np.abs(scores[..., -1] - raw)) > 1e-8):
        raise ValueError("The empty or full coalition disagrees with direct prediction")
    phi = _shapley(scores)
    error = float(np.max(np.abs(baseline[:, None] + phi.sum(axis=-1) - raw)))
    if not np.isfinite(error) or error > 1e-8:
        raise ValueError("The coalition contributions do not reconstruct the logits")
    return phi, baseline, raw, error


def _native(model, sample, ref, groups, base, raw):
    origin, terms = model.explain(sample, reference=ref, groups=groups)
    origin = _check(origin, ())
    phi = _check(terms, (ROWS, sample.shape[1] if groups is None else PLAYERS))
    if abs(origin - base) > 1e-8 or np.max(np.abs(origin + phi.sum(axis=1) - raw)) > 1e-8:
        raise ValueError("The native contributions do not reconstruct the logits")
    return phi


def _norm(matrix):
    return float(np.mean(np.sum(np.abs(matrix), axis=1)))


def evaluate(model, x, z, cols, truth, exact, own):
    """Compare every model on five named fields and a single joint nuisance player.

    The fifth field stays separate even under a law with just four active
    fields. Only the optional native diagnostic plays the full column game.
    """
    refs = np.asarray(x[:REFS], dtype=np.float64)
    sample = np.asarray(z[:ROWS], dtype=np.float64)
    cols = np.asarray(cols)
    if (sample.ndim != 2 or sample.shape[1] < PLAYERS or cols.shape != (PLAYERS-1,)
            or cols.dtype.kind not in "iu" or len(np.unique(cols)) != PLAYERS-1
            or (cols < 0).any() or (cols >= sample.shape[1]).any()):
        raise ValueError("Expected five distinct column indices and at least one nuisance field")
    width = sample.shape[1]
    _check(sample, (ROWS, width))
    _check(refs, (REFS, width))
    cols = cols.astype(np.int64, copy=False)
    groups = np.full(width, PLAYERS-1, dtype=np.int64)
    groups[cols] = np.arange(PLAYERS-1)
    noise = groups == PLAYERS-1
    masks = (np.arange(1 << PLAYERS)[:, None] & (1 << groups)) != 0
    grid = np.where(masks, sample[None, :, None, :], refs[:, None, None, :])
    grid = np.ascontiguousarray(grid.reshape(-1, width))

    target = np.stack([_check(exact(sample, ref), sample.shape) for ref in refs])
    goal = np.zeros((REFS, ROWS, PLAYERS))
    goal[..., :-1] = target[..., cols]
    oracle, _, _, _ = _game(truth, grid, sample, refs)
    if np.any(target[..., noise] != 0.) or np.max(np.abs(goal - oracle)) > 1e-10:
        raise ValueError("Analytic truth disagrees with the assumed six-player game")

    values, base, raw, efficiency = _game(model.decision_function, grid, sample, refs)
    goal = goal.mean(axis=0)
    phi = values.mean(axis=0)
    out = dict(error=_norm(phi-goal), off=_norm(phi[:, -1:]), zero=_norm(goal),
               efficiency=efficiency, game=digest(sample, refs, cols, groups, goal), phi=digest(phi),
               native_error=None, native_off=None, native_gap=None)
    if own:
        full, gaps = [], []
        for i, ref in enumerate(refs):
            grouped = _native(model, sample, ref, groups, base[i], raw)
            gaps.append(float(np.max(np.abs(grouped - values[i]))))
            full.append(_native(model, sample, ref, None, base[i], raw))
        columns = np.mean(full, axis=0)
        out.update(native_error=_norm(columns-target.mean(axis=0)),
                   native_off=_norm(columns[:, noise]), native_gap=max(gaps))
    return out
