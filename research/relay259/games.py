"""Common fixed-reference games for the mean logit, on original fields."""
from hashlib import sha256

import numpy as np

from research.capped246.data import digest
from research.capped246.ledger import require
from research.carte258 import measure, native_shap
from research.external101 import run as match


SEED = 259031
BATCH = 32768
TOL = 1.e-8


def _logits(predict, rows):
    """Evaluate distinct hybrids in bounded blocks, restoring their original order."""
    out = np.empty(len(rows))
    for pos in range(0, len(rows), BATCH):
        x = np.ascontiguousarray(rows[pos:pos+BATCH], dtype=np.float64)
        keys = x.view(f"V{x.strides[0]}").ravel()
        _, first, ids = np.unique(keys, return_index=True, return_inverse=True)
        values = np.asarray(predict(x[first]), dtype=np.float64)
        require(values.shape == first.shape and np.isfinite(values).all(), "Expected one finite logit per row")
        out[pos:pos+len(x)] = values[ids]
    return out


def _orders(task, p):
    """Independent four draws per (reference, query), paired with their reversals."""
    tag = int.from_bytes(sha256(task.encode()).digest()[:4], "little")
    rng = np.random.default_rng([SEED, tag])
    fields = np.arange(p, dtype=np.int64)
    forward = rng.permuted(np.broadcast_to(fields, (8, 32, 4, p)), axis=-1)
    return np.concatenate([forward, forward[..., ::-1]], axis=2)


def _sample(task, train, sample, predict):
    p = train.shape[1]
    plan = match.design(task, train, sample, np.arange(p))
    refs = train[np.r_[plan.background, plan.reserve]]
    orders = _orders(task, p)
    design = digest(sample, refs, plan.groups, orders)
    scores = predict(np.vstack([refs, sample]))
    base, full = scores[:8], scores[8:]
    phi = np.zeros((8, 32, p))
    # Keep both endpoints out of the buffer. Every path uses the same endpoints,
    # so its marginal differences telescope even for highly nonlinear models.
    buffer = np.empty((max(BATCH, 8*(p-1)), p))
    pending = []
    used = 0

    def flush():
        raw = predict(buffer[:used])
        for i, j, order, start, stop in pending:
            path = np.empty((8, order.shape[1]+1))
            path[:, 0], path[:, -1] = base[i], full[j]
            path[:, 1:-1] = raw[start:stop].reshape(8, -1)
            phi[i, j] = np.bincount(order.ravel(), weights=np.diff(path).ravel(), minlength=p) / 8
        pending.clear()

    for i, ref in enumerate(refs):
        for j, query in enumerate(sample):
            active = ref != query
            d = int(active.sum())
            if d <= 1:
                phi[i, j, active] = full[j] - base[i]
                continue
            length = 8*(d-1)
            if used + length > len(buffer):
                flush()
                used = 0
            # Restrict a full random permutation to the non-dummy fields.
            order = orders[i, j]
            order = order[active[order]].reshape(8, d)
            rank = np.full((8, p), d)
            rank[np.arange(8)[:, None], order] = np.arange(d)
            mask = rank[:, None, :] < np.arange(1, d)[None, :, None]
            buffer[used:used+length] = np.where(mask, query, ref).reshape(length, p)
            pending.append((i, j, order, used, used+length))
            used += length
    if used:
        flush()
    return base, phi, design, refs


def audit(task, train, test, predict, exact=None):
    """Compare mean logits on 258's eight references and first 32 test queries.

    predict(rows) returns shape (n,). If supplied, exact(rows, reference) returns
    one scalar base and a matrix of contributions on the original fields.
    """
    train, sample = np.asarray(train), np.asarray(test)[:32]
    require(train.ndim == sample.ndim == 2 and len(train) >= 8 and len(sample) == 32
            and train.shape[1] == sample.shape[1] >= 2
            and np.isfinite(train).all() and np.isfinite(sample).all(), "Invalid game inputs")
    p = train.shape[1]

    def score(x):
        return _logits(predict, x)

    if p <= 10:
        base, phi, design, errors, _, refs = native_shap.generic_games(
            task, train, sample, range(p), lambda x: score(x)[:, None])
        base, phi, worst = base[:, 0], phi[..., 0], errors[0]
    else:
        base, phi, design, refs = _sample(task, train, sample, score)
        worst = 0.
    actual = score(np.vstack([refs, sample]))
    worst = max(worst, float(np.max(np.abs(actual[:8] - base))))
    report = measure.display(base, phi, actual[8:], sample, refs, design, score, worst)
    require(report["error"] < TOL, "Logit reconstruction")
    report.update(kind="exact" if p <= 10 else "sample", mae=None, cross=None, exact_display=None)
    if exact is not None:
        b, v = zip(*(exact(sample, ref) for ref in refs), strict=True)
        b, v = np.asarray(b, dtype=np.float64), np.asarray(v, dtype=np.float64)
        require(b.shape == base.shape and v.shape == phi.shape and np.isfinite(b).all()
                and np.isfinite(v).all(), "Invalid exact attribution")
        gap = np.abs(v-phi)
        report["mae"] = float(gap.mean())
        report["cross"] = float(max(gap.max(), np.max(np.abs(b-base))))
        delta = float(np.max(np.abs(b-actual[:8])))
        require(delta < TOL and np.max(np.abs(v.sum(axis=2)+b[:, None]-actual[8:])) < TOL,
                "Exact logit reconstruction")
        if p <= 10:
            require(report["cross"] < TOL, "Exact enumeration discrepancy")
        else:
            report["exact_display"] = measure.display(b, v, actual[8:], sample, refs, design, score, delta)
            require(report["exact_display"]["error"] < TOL, "Exact display reconstruction")
    return report
