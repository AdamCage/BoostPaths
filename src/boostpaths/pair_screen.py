"""Candidate search and validation for a second interaction fit (069)."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from .blend_components import term
from .decisionpair import baseline
from .direction_kernel import njit
from .pairboost import boundaries, paths


def representatives(x):
    """Collapse constants and equivalent binary partitions on the current rows."""
    seen = set()
    keep = []
    for j, col in enumerate(x.T):
        same = col == col[0]
        if same.all():
            continue
        if np.all(col[~same] == col[np.argmin(same)]):
            key = np.packbits(same).tobytes()
            if key in seen:
                continue
            seen.add(key)
        keep.append(j)
    return np.array(keep, dtype=int)


@njit(cache=True)
def _candidate(ids, n, total, sizes, ones, left, right, joint, positive, best, ii, jj):
    for i in range(left, right):
        for j in range(i + 1, len(ids)):
            if ids[i] == ids[j]:
                continue
            a = joint[i - left, j]
            b = sizes[i] - a
            c = sizes[j] - a
            d = n - a - b - c
            if min(a, b, c, d) < 3:
                continue
            u = positive[i - left, j]
            v = ones[i] - u
            w = ones[j] - u
            t = total - u - v - w
            h = 4.0 / (1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d)
            s = h * (u / a - v / b - w / c + t / d)
            score = 0.5 * (s * s / (1 + h) - np.log(1 + h))
            if score > best + 1e-12:
                best, ii, jj = score, ids[i], ids[j]
    return best, ii, jj


def scan(x, y, seed=0):
    """One inexpensive scan of all supported coarse threshold pairs."""
    keep = representatives(x)
    if len(keep) < 2:
        return None
    local, cuts = boundaries(x[:, keep], 2 if x.shape[1] > 128 else 4)
    indices = keep[local]
    ids = np.repeat(indices, [len(t) for t in cuts])
    split = np.concatenate(cuts)
    masks = np.ascontiguousarray(x.T[ids] <= split[:, None], dtype=float)
    sizes = masks.sum(axis=1)
    valid = (sizes >= 6) & (sizes <= len(x) - 6)
    ids, sizes, masks = ids[valid], sizes[valid], masks[valid]
    if len(ids) < 2:
        return None
    pos = masks * y
    ones = pos.sum(axis=1)
    best, ii, jj = -np.inf, -1, -1
    for left in range(0, len(ids), 256):
        right = min(left + 256, len(ids))
        best, ii, jj = _candidate(
            ids,
            len(x),
            y.sum(),
            sizes,
            ones,
            left,
            right,
            masks[left:right] @ masks.T,
            pos[left:right] @ masks.T,
            best,
            ii,
            jj,
        )
    return (int(ii), int(jj)) if ii >= 0 else None


def path(x, y, seed):
    """Rank supported winning splits by energy on two ordinary Fresh paths."""
    keep = representatives(x)
    if len(keep) < 2:
        return None
    energy = {}
    for model in paths(x[:, keep], y, seed, "fresh", members=2):
        for t in np.flatnonzero((model.splits[:, 1] >= 0) & (model.trace[:, 6] > 0)):
            i, j, u, v = model.splits[t]
            a, b = keep[model.active[[i, j]]]
            cell = (x[:, a] > model.cuts[i][u]).astype(int) + 2 * (
                x[:, b] > model.cuts[j][v]
            )
            if np.bincount(cell, minlength=4).min() < 3:
                continue
            key = (int(min(a, b)), int(max(a, b)))
            energy[key] = energy.get(key, 0.0) + model.trace[t, 6] ** 2
    return min(energy, key=lambda k: (-energy[k], k), default=None)


@dataclass(frozen=True)
class Decision:
    pair: tuple | None
    proposed: tuple
    scores: tuple
    radii: tuple

    @property
    def support(self):
        return 0 if self.pair is None else self.proposed.count(self.pair)

    def weight(self, rule):
        if self.pair is None or rule == "off":
            return 0.0
        if rule == "force":
            return 1.0
        s = sum(self.scores)
        v = sum(self.radii)
        plain = float(np.clip(s / (v + 4.0), 0.0, 1.0))
        if rule == "smooth":
            return plain
        if rule in ("soft", "stable"):
            if rule == "stable" and self.support < 2:
                return 0.0
            return float(np.clip((s - np.sqrt(v)) / (v + 4.0), 0.0, 1.0))
        if rule not in ("robust", "hard"):
            raise ValueError("Unknown decision rule")
        if self.support < 2 or s <= max(self.scores) or s <= 1.5 * np.sqrt(v):
            return 0.0
        return 1.0 if rule == "hard" else plain


def assess(x, y, parts, seed, cv, search):
    """Assess a policy over all held-out rows. The pair may change by fold."""
    nominate = {"scan": scan, "path": path}[search]
    proposals, scores, radii = [], [], []
    for i, (a, v) in enumerate(parts):
        key = nominate(x[a], y[a], seed + 8192 * i)
        proposals.append(key)
        fitted = term(x[a], y[a], key) if key is not None else None
        if fitted is None:
            scores.append(0.0)
            radii.append(0.0)
            continue
        incr = fitted.margin(x[v])
        ref = baseline(y[a]) + cv[v, 1:3] @ [0.7, 0.3]
        scores.append(float(incr @ (y[v] - expit(ref))))
        radii.append(float(0.25 * (incr @ incr)))
    pair = nominate(x, y, seed + 24576)
    return Decision(pair, tuple(proposals), tuple(scores), tuple(radii))
