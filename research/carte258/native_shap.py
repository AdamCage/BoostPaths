"""Exact fixed-reference Shapley games for native predictors on small tables.

All models see the same hybrid rows. A field that agrees between query and
reference is a dummy player, so we can remove it and assign its credit zero.
For the remaining d fields we enumerate all 2**d subsets, in bounded batches.
"""

from functools import lru_cache
from math import comb
from time import process_time_ns

import numpy as np

from research.capped246.data import digest
from research.external101 import run as match
from research.guarded247.audit import N


MAX_FIELDS = 14
BATCH = 65536


@lru_cache(maxsize=MAX_FIELDS)
def _weights(d):
    """Coefficient of each coalition value in each player's Shapley sum."""
    masks = np.arange(1 << d, dtype=np.int32)
    membership = (masks[None, :] & (1 << np.arange(d)[:, None])) != 0
    size = membership.sum(axis=0)
    weights = np.array([1.0 / (d * comb(d-1, s)) for s in range(d)])
    # The other d-1 players determine the weight on both sides of the edge.
    coeff = weights[size - membership.astype(np.int8)]
    coeff[~membership] *= -1
    coeff.setflags(write=False)
    return coeff


def _logits(predict, rows, models=None):
    raw = np.asarray(predict(rows), dtype=np.float64)
    if (raw.ndim != 2 or raw.shape[0] != len(rows) or not raw.shape[1]
            or (models is not None and raw.shape[1] != models) or not np.isfinite(raw).all()):
        raise ValueError("Expected finite logits with one column per model")
    return raw


def generic_games(task, train, test, groups, predict):
    """Use the same query order, references and design digest as study 257.

    predict(float64_rows) returns a matrix of component logits. Results are
    bases[reference, model], phi[reference, query, field, model], design hash,
    per-model maximum errors, apportioned CPU times in ns, and reference rows.
    Timings divide the cost of the shared batched computation equally.
    """
    train, test, groups = map(np.asarray, (train, test, groups))
    if (train.ndim != 2 or test.ndim != 2 or train.shape[1] != test.shape[1]
            or train.dtype.kind not in "biuf" or test.dtype.kind not in "biuf"):
        raise ValueError("Expected aligned numeric matrices")
    sample = test[:N]
    design = match.design(task, train, sample, groups)
    mapping = design.groups
    p = int(mapping.max()) + 1
    if p > MAX_FIELDS:
        raise ValueError(f"Exact enumeration supports at most {MAX_FIELDS} original fields")
    ref = train[np.r_[design.background, design.reserve]]
    design_hash = digest(sample, ref, mapping)
    start = process_time_ns()
    rows = np.ascontiguousarray(np.vstack((ref, sample)), dtype=np.float64)
    if not np.isfinite(rows).all():
        raise ValueError("Expected finite inputs")
    logits = _logits(predict, rows)
    b, x = rows[:len(ref)], rows[len(ref):]
    bases, full = logits[:len(ref)], logits[len(ref):]
    m = logits.shape[1]
    phi = np.zeros((len(b), len(x), p, m))
    errors = np.zeros(m)

    # Pack games with the same number of active players, even when their
    # identities differ. All columns of one original field switch together.
    batches = {}
    for i, r in enumerate(b):
        for j, q in enumerate(x):
            active = np.unique(mapping[r != q])
            if len(active) == 1:
                phi[i, j, active[0]] = full[j] - bases[i]
            elif len(active) > 1:
                batches.setdefault(len(active), []).append((i, j, active))
    for d, gameset in batches.items():
        n = 1 << d
        chunk = max(1, BATCH // n)
        masks = np.arange(n, dtype=np.int32)
        weights = _weights(d)
        for pos in range(0, len(gameset), chunk):
            i, j, active = map(np.asarray, zip(*gameset[pos:pos + chunk]))
            idx = np.arange(len(i))
            bits = np.zeros((len(i), p), dtype=np.int32)
            bits[idx[:, None], active] = 1 << np.arange(d)
            selected = (bits[:, None, mapping] & masks[None, :, None]) != 0
            hybrid = np.where(selected, x[j, None, :], b[i, None, :])
            raw = _logits(predict, hybrid.reshape(-1, x.shape[1]), m).reshape(len(i), n, m)
            errors = np.maximum(errors, np.abs(raw[:, 0] - bases[i]).max(axis=0))
            errors = np.maximum(errors, np.abs(raw[:, -1] - full[j]).max(axis=0))
            # Center before summing to avoid cancellation by a constant bias.
            phi[i[:, None], j[:, None], active] = weights @ (raw - raw[:, :1])
    errors = np.maximum(errors, np.abs(bases[:, None] + phi.sum(axis=2) - full).max(axis=(0, 1)))
    share, remainder = divmod(process_time_ns() - start, m)
    times = [share + int(i < remainder) for i in range(m)]
    return bases, phi, design_hash, errors.tolist(), times, ref


def games(task, train, test, groups, cats, models):
    """Compute native CatBoost logits directly on each interventional hybrid.

    A single CatBoost Pool per batch amortizes preprocessing across paths.
    Pandas categorical columns retain the integer keys of native.frame and
    let CatBoost hash each distinct key once per column in each pool.
    """
    from catboost import Pool
    import pandas as pd
    from research.energy255.native import frame

    groups, cats, models = list(groups), list(cats), tuple(models)
    if not models or any(sorted(m.get_cat_feature_indices()) != sorted(cats) for m in models):
        raise ValueError("Expected fitted CatBoost models with the same categorical schema")

    def predict(rows):
        table = frame(rows, groups, cats)
        for k in cats:
            table[str(k)] = pd.Categorical(table[str(k)])
        pool = Pool(table, cat_features=cats, thread_count=1)
        return np.column_stack([m.predict(pool, prediction_type="RawFormulaVal", thread_count=1)
                                for m in models])

    return generic_games(task, train, test, groups, predict)
