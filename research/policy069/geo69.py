"""069 exploratory local correction, independent of production estimators."""

import argparse
import hashlib
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

for library in ("OPENBLAS", "MKL", "NUMEXPR", "OMP", "NUMBA"):
    os.environ[library + "_NUM_THREADS"] = "1"
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / folder) for folder in ("signal066", "confirm068")]

import data66
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import catwide65  # isort: skip
from boostpaths import blendpair as bp

ROOT = HERE.parents[1]
OUT = ROOT / "outputs" / "policy069" / "geo"
GEO = {
    "codam": (2, 1),
    "nycrane": (1, 0),
    "nyhousing": (1, 0),
    "cosnap": (0, 1),
    "edgarage": (3, 2),
    "edfruit": (3, 2),
    "edwork": (1, 0),
    "winwalk": (0, 1),
    "wincycle": (1, 2),
}
CANADA = ["edgarage", "edwork", "edfruit", "wincycle", "winwalk", "nswild"]
SEED = 690731


def loss(y, z):
    return float((np.logaddexp(0.0, z) - y * z).mean())


@dataclass
class Local:
    features: np.ndarray
    support: np.ndarray
    ranks: np.ndarray
    y: np.ndarray
    b: float
    narrow: bool

    @staticmethod
    def transform(support, x):
        return (
            np.column_stack(
                [
                    (
                        np.searchsorted(col, val, "left")
                        + np.searchsorted(col, val, "right")
                    )
                    / (2 * len(col))
                    for col, val in zip(support.T, x.T, strict=True)
                ]
            )
            if x.shape[1]
            else np.empty_like(x)
        )

    @classmethod
    def fit(cls, x, y):
        count = 1 + np.count_nonzero(np.diff(np.sort(x, axis=0), axis=0), axis=0)
        features = np.flatnonzero(2 * count >= len(x))
        narrow = 2 <= len(features) <= 6
        if not narrow:
            features = np.flatnonzero(count > 1)
        support = np.sort(x[:, features], axis=0)
        return cls(
            features,
            support,
            cls.transform(support, x[:, features]),
            y,
            bp.baseline(y),
            narrow,
        )

    def predict(self, x):
        if not self.features.size:
            return np.full(len(x), self.b)
        d = cdist(
            self.transform(self.support, x[:, self.features]),
            self.ranks,
            metric="sqeuclidean",
        )
        h = np.maximum(np.partition(d, 4, axis=1)[:, 4], 1e-12)
        w = np.exp(-d / h[:, None])
        return logit((w @ self.y + 2 * expit(self.b)) / (w.sum(1) + 2))


@dataclass
class Policy:
    local: Local
    eta: float = 0.0
    score: float = 0.0
    v: float = 0.0
    support: int = 0
    skill: float = 0.0
    bound: float = 0.0

    @classmethod
    def fit(cls, x, y, parts, cv):
        local = Local.fit(x, y)
        if not parts:
            return cls(local)
        z = np.full(len(y), np.nan)
        m, b = np.empty_like(z), np.empty_like(z)
        for a, v in parts:
            fit = Local.fit(x[a], y[a])
            b[v] = fit.b
            m[v] = fit.predict(x[v])
            z[v] = fit.b + cv[v, 1:3] @ [0.7, 0.3]
        assert np.isfinite(z).all()
        d = m - z
        g = d * (y - expit(z))
        support = sum(int(g[v].sum() > 0) for _, v in parts)
        s = float(g.sum())
        v = float(d @ d / 4)
        skill = loss(y, b) - loss(y, m)
        eta = (
            float(np.clip((s - 0.5 * np.sqrt(v)) / (v + 2), 0, 0.65))
            if support >= 2 and skill > 0
            else 0.0
        )
        bound = (s * eta - 0.5 * v * eta**2) / len(y)
        assert loss(y, z) - loss(y, z + eta * d) + 1e-12 >= bound >= 0
        return cls(local, eta, s, v, support, skill, bound)

    def correct(self, test, z):
        if self.eta == 0:
            return z
        return z + self.eta * (self.local.predict(test) - z)


def train(x, y, folds, seed):
    """Reuse the actual training-fold predictions in a single-threaded worker."""
    oof = []
    original = bp.heldout

    def capture(*args):
        values = original(*args)
        oof.append((args[2], values[0]))
        return values

    with patch.object(bp, "heldout", capture):
        start = time.process_time_ns()
        off = bp.BlendPairBoost(seed=seed, policy="off").fit(x, y, folds=folds)
        base = time.process_time_ns() - start
    assert len(oof) == int(not off.fallback_)
    start = time.process_time_ns()
    model = Policy.fit(x, y, *(oof[0] if oof else ([], None)))
    extra = time.process_time_ns() - start
    return off, model, base, extra


def trial(x, y, folds, seed, test, yt):
    off, model, base, extra = train(x, y, folds, seed)
    start = time.process_time_ns()
    cat = catwide65.fit(x, y, folds, seed)
    cc = time.process_time_ns() - start
    z = off.decision_function(test)
    w = model.eta
    corrected = model.correct(test, z)
    m = model.local.predict(test)
    b = model.local.b
    if w == 0:
        assert np.array_equal(corrected, z)
    else:
        np.testing.assert_array_equal(corrected, z + w * (m - z))
    scores = {
        "off": loss(yt, z),
        "cat": loss(yt, cat.decision_function(test)),
        "auto": loss(yt, corrected),
        "flat": loss(yt, z + w * (b - z)),
        "fixed": loss(yt, z + 0.25 * (m - z)),
        "shrunk": loss(yt, z + 0.25 * (b - z)),
    }
    return dict(
        **scores,
        eta=w,
        active=int(w > 0),
        narrow=int(model.local.narrow),
        dims=len(model.local.features),
        support=model.support,
        score=model.score,
        v=model.v,
        skill=model.skill,
        bound=model.bound,
        fallback=int(off.fallback_),
        base_ns=base,
        extra_ns=extra,
        cat_ns=cc,
    )


def quarters(task, x):
    xy = x[:, GEO[task]]
    if task == "wincycle":
        xy = 0.5 * (xy + x[:, [3, 4]])

    def cut(ids, axis):
        first, second = xy[ids, axis], xy[ids, 1 - axis]
        order = ids[np.lexsort((second, first))]
        gaps = np.flatnonzero(np.any(np.diff(xy[order], axis=0) != 0, axis=1)) + 1
        k = gaps[np.argmin(abs(2 * gaps - len(order)))]
        return order[:k], order[k:]

    blocks = [q for ids in cut(np.arange(len(x)), 0) for q in cut(ids, 1)]
    assert sum(len(np.unique(xy[q], axis=0)) for q in blocks) == len(
        np.unique(xy, axis=0)
    )
    return blocks


def splits(task, x):
    n = len(x)
    blocks = quarters(task, x) if task in GEO else None
    sizes = (
        list(map(len, blocks))
        if blocks
        else list(map(len, np.array_split(np.arange(n), 4)))
    )
    for cycle in range(2):
        rng = np.random.default_rng(
            [SEED, int.from_bytes(task.encode(), "little"), cycle]
        )
        random = np.split(rng.permutation(n), np.cumsum(sizes)[:-1])
        for i, q in enumerate(random):
            order = rng.permutation(n)
            seed = int(rng.integers(1 << 30))
            tests = {"random": q[: n - 128]}
            if blocks:
                tests["spatial"] = blocks[i]
            for scheme, te in tests.items():
                tr = order[~np.isin(order, te)][:128]
                assert len(tr) == 128 and not np.intersect1d(tr, te).size
                yield scheme, 4 * cycle + i, tr, te, seed


def tasks():
    import civic68
    import world68

    civic = civic68.panels()
    canada = [row for row in world68.panels() if row[0] in CANADA]
    pilot = sorted(data66.tables("pilot"), key=lambda row: row[1])
    assert (len(civic), len(canada), len(pilot)) == (11, 6, 67)
    return [("registry", *row) for row in civic + canada] + [
        ("pilot", *row[1:]) for row in pilot[::5]
    ]


def run(arg):
    group, task, x, y = arg
    rows = []
    with threadpool_limits(limits=1):
        for scheme, r, tr, te, seed in splits(task, x):
            for n in (64, 128):
                a = tr[:n]
                folds = data66.old.split(x, y, a, seed)
                result = trial(x[a], y[a], folds, seed, x[te], y[te])
                digest = hashlib.sha256(
                    np.r_[a, te].astype("<i8").tobytes()
                ).hexdigest()
                rows.append(
                    dict(
                        group=group,
                        task=task,
                        scheme=scheme,
                        repeat=r,
                        n=n,
                        ntest=len(te),
                        seed=seed,
                        indices_sha256=digest,
                        **result,
                    )
                )
    print("Finished", task, len(rows), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [record for block in pool.map(run, tasks()) for record in block]
    assert len(rows) == 640
    pd.DataFrame(rows).to_csv(OUT / "geo_rows.csv", index=False)


if __name__ == "__main__":
    main()
