"""067. Targeted second pass on one interaction, with centered split directions."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, softmax

from boostpaths.decisionpair import baseline, paths_local
from boostpaths.pairboost import boundaries
from boostpaths.validated_kernel import evidence


@dataclass
class Term:
    pair: tuple
    cuts: tuple
    grid: np.ndarray

    def margin(self, x):
        a, b = self.pair
        return self.grid[
            np.searchsorted(self.cuts[0], x[:, a]),
            np.searchsorted(self.cuts[1], x[:, b]),
        ]


def term(x, y, pair):
    """Integrate all admissible splits, storing one at most 8 by 8 function."""
    active, cuts = boundaries(x[:, pair], 8)
    if len(active) != 2:
        return None
    aa, bb = cuts
    a, b = pair
    i, j = np.searchsorted(aa, x[:, a]), np.searchsorted(bb, x[:, b])
    n, m = len(aa) + 1, len(bb) + 1
    idx = i * m + j

    def cells(weight):
        grid = np.bincount(idx, weights=weight, minlength=n * m).reshape(n, m)
        cum = grid.cumsum(axis=0).cumsum(axis=1)
        both = cum[:-1, :-1]
        lower, left = cum[None, -1, :-1] - both, cum[:-1, -1, None] - both
        return np.stack((both, lower, left, cum[-1, -1] - lower - left - both), axis=-1)

    sizes = cells(None)
    u, v = np.where(sizes.min(axis=2) >= 3)
    if not u.size:
        return None
    counts = sizes[u, v]
    pos = cells(y.astype(float))[u, v]
    harmonic = 4.0 / (1.0 / counts).sum(axis=1)
    contrast = harmonic[:, None] * np.array([1.0, -1.0, -1.0, 1.0]) / counts
    s = (pos * contrast).sum(axis=1)
    # sum(n_k * contrast_k**2) = 4 * harmonic
    precision = 1.0 + harmonic
    weight = softmax(0.5 * (s * s / precision - np.log(precision)))
    rows = contrast * (weight * s / precision)[:, None]
    which = (np.arange(n)[None, :, None] > u[:, None, None]).astype(int) + 2 * (
        np.arange(m)[None, None, :] > v[:, None, None]
    )
    table = rows[np.arange(len(rows))[:, None, None], which].sum(axis=0)
    return Term(pair, cuts, table)


def proposals(x, y, folds, seed, cv, local_paths=None):
    """Each split restricts candidates and trains the proposed terms without its holdout."""
    scores = {}
    for i, (a, v) in enumerate(folds):
        xx, yy = x[a], y[a]
        paths = (
            paths_local(xx, yy, seed + 8192 * i)
            if local_paths is None
            else local_paths[i]
        )
        ref = cv[v][:, [4, 5]] @ [0.7, 0.3] + baseline(yy)
        rest = y[v] - expit(ref)
        for key, (s, b) in evidence(paths, x[v], y[v], ref).items():
            rec = scores.setdefault(key, np.zeros(4))
            rec[0] += s - 0.5 * b
            rec[3] += 1
            fitted = term(xx, yy, key)
            if fitted is None:
                continue
            d = fitted.margin(x[v])
            rec[1] += d @ rest
            rec[2] += 0.25 * (d @ d)
    return scores


def select(scores, kind):
    if not scores:
        return None, -np.inf, 0.0
    if kind not in ("local", "term"):
        raise ValueError(kind)

    def score(key):
        e, u, v, _ = scores[key]
        return e if kind == "local" else u - 0.5 * v

    best = max(sorted(scores), key=score)
    _, u, v, _ = scores[best]
    return best, float(score(best)), float(np.clip(u / (4 + v), 0.0, 1.0))


def refit(x, y, scores, kind="term", cut=8, rule="soft"):
    key, bound, factor = select(scores, kind)
    if key is None or (cut and bound <= np.log(cut)):
        return None, 0.0
    alpha = 1.0 if rule == "full" else factor
    if alpha <= 0:
        return None, 0.0
    model = term(x, y, key)
    return model, alpha if model is not None else 0.0
