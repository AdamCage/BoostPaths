"""Fold metrics and common test queries for external transfer in study 263."""
from hashlib import sha256

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from research.capped246.data import digest
from research.capped246.ledger import require

REPEATED = ("parkinson", "mice", "musk", "circor")
CONSTANT = ("parkinson", "mice", "musk")
TEMPORAL = ("ttc", "shelter", "gas")
SINGLE = ("icu", "trans")


def _ids(task, ids):
    require(isinstance(task, str) and task in REPEATED + TEMPORAL + SINGLE, "Unknown source")
    u = np.asarray(ids)
    require(u.ndim == 1 and len(u) > 0, "Expected a nonempty ID vector")
    if u.dtype.kind in "iuf":
        require(np.isfinite(u).all() and (u >= 0).all()
                and (u.dtype.kind != "f" or np.equal(u, np.floor(u)).all()), "Invalid unit code")
    else:
        require(task in REPEATED + SINGLE and all(isinstance(s, str) and s.strip() for s in u),
                "Invalid unit name")
    if task in SINGLE:
        require(len(np.unique(u)) == len(u), "Expected distinct row IDs")
    if task == "gas":
        require(set(u) == {9, 10}, "Expected both Gas test series 9 and 10 only")
    return u


def summarize(task, y, logit, ids):
    """Score one held-out fold. The IDs are evaluation units or temporal blocks."""
    y, f, u = np.asarray(y), np.asarray(logit), _ids(task, ids)
    require(y.shape == f.shape == u.shape and y.dtype.kind in "biuf" and set(y) == {0, 1}
            and f.dtype.kind in "iuf" and np.isfinite(f).all(), "Outcome or logit")
    f = np.asarray(f, dtype=float)
    levels, first, groups, sizes = np.unique(u, return_index=True, return_inverse=True,
                                             return_counts=True)
    groups = groups.ravel()
    if task in CONSTANT:
        require(np.array_equal(y, y[first][groups]), "Changing group label")
    loss = np.logaddexp(0., (1.-2.*y)*f)
    brier = (y-expit(f))**2
    w = 1./sizes[groups] if task in REPEATED else np.ones(len(y))
    n = len(sizes) if task in REPEATED else len(y)
    item = dict(digest=digest(f), rows=len(y), units=n,
                loss=float(np.average(loss, weights=w)), brier=float(np.average(brier, weights=w)),
                auc=float(roc_auc_score(y, f, sample_weight=w)),
                row_loss=float(loss.mean()), row_brier=float(brier.mean()),
                row_auc=float(roc_auc_score(y, f)))
    if task in CONSTANT:
        # Negative log of the mean true-class probability, even when expit saturates.
        maximum = np.full(n, -np.inf)
        np.maximum.at(maximum, groups, -loss)
        totals = np.bincount(groups, weights=np.exp(-loss-maximum[groups]))
        item["pooled_loss"] = float(np.mean(np.log(sizes)-maximum-np.log(totals)))
    if task in TEMPORAL:
        block = np.bincount(groups, weights=loss)/sizes
        item["equal_block_loss"] = float(block.mean())
        if task == "gas":
            item["series_loss"] = {str(int(k)): float(v) for k, v in zip(levels, block, strict=True)}
    require(all(np.isfinite(v) for v in item.values() if isinstance(v, float)), "Nonfinite metric")
    return item


def queries(task, j, ids):
    """Sample 32 distinct indices, cycling through subjects before taking extra rows."""
    u = _ids(task, ids)
    require(isinstance(j, (int, np.integer)) and not isinstance(j, bool) and j >= 0,
            "Invalid fold index")
    require(len(u) >= 32, "Insufficient queries")
    token = int.from_bytes(sha256(task.encode()).digest()[:4], "little")
    rng = np.random.default_rng([263021, token, int(j)])
    perm = rng.permutation(len(u))
    if task not in REPEATED:
        return perm[:32]
    rank = np.empty(len(u), dtype=np.int64)
    counter = {}
    for k in perm:
        rank[k] = counter.get(u[k], 0)
        counter[u[k]] = rank[k]+1
    # One row per eligible subject in each pass, randomized independently within passes.
    return perm[np.lexsort((rng.random(len(u)), rank[perm]))][:32]
