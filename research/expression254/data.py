"""Reconstruct the public panel and the synthetic laws for experiment 254."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

from boostpaths.holdout_data import _SOURCES, _download


REAL = ("banknote", "wine", "wdbc", "ionosphere", "donation", "credit")
SYNTH = ("ros", "product", "weak", "radial", "triple", "quad", "prodtriple",
         "segment", "noise", "additive", "axis", "stress", "permuted")


@dataclass
class Split:
    X: np.ndarray
    y: np.ndarray
    p: np.ndarray | None
    ids: np.ndarray


@dataclass
class Dataset:
    train: Split
    valid: Split
    test: Split
    names: list[str]
    eligible: np.ndarray
    cats: tuple[int, ...] = ()
    truth: tuple[tuple[str, tuple[int, ...]], ...] = ()
    segment: int | None = None
    thresholds: tuple[float, ...] = ()
    shift: Split | None = None


def load(name: str, seed: int, small: bool = False) -> Dataset:
    if name in SYNTH:
        return _synthetic(name, seed, small)
    if name in REAL and not small:
        return _real(name, seed)
    raise ValueError(f"Unknown experiment 254 dataset: {name}, small={small}")


# Indices are in the latent (unpermuted) table. This metadata never enters
# blind search. No diagonal/rotated copies of an input are supplied to a model.
_BOUNDARIES = {
    "ros": (("ratio", (0, 1), .2),),
    "product": (("prod", (0, 1), .35),),
    "weak": (("prod", (0, 1), .05),),
    "radial": (("radius", (0, 1), 1.4),),
    "triple": (("diff_div", (0, 1, 2), .65),),
    "quad": (("diff_sum", (0, 1, 2, 3), .45),),
    "prodtriple": (("prod_div", (0, 1, 2), .25),),
    "segment": (("ratio", (0, 1), .2), ("prod", (2, 3), .05)),
    "axis": (("axis", (0,), .15),),
    "stress": (("ratio", (0, 1), .2),),
}


def _draw(name, streams, n, order, offset, scale=1.):
    features, labels, extra = map(np.random.default_rng, streams.spawn(3))
    # Identical first four source fields and label draws in a small repeat.
    x = features.normal(size=(n, 4))
    a, b, c, d = x.T
    if name in ("ros", "segment"):
        b[:] = scale * np.exp(features.uniform(-4., 4., n))
        margin = features.uniform(-.3, .7, n)
        a[:] = b * margin
        right = margin > .2
        if name == "segment":
            segment = features.integers(0, 2, n)
            right = np.where(segment, c*d > .05, right)
            x = np.column_stack((x, segment))
    elif name == "product":
        a += .7
        b += .5
        right = a*b > .35
    elif name == "weak":
        right = a*b > .05
    elif name == "radial":
        right = a*a + b*b > 1.4
    elif name in ("triple", "quad", "prodtriple"):
        c[:] = features.uniform(.4, 1.6, n)
        if name == "quad":
            d[:] = features.uniform(.4, 1.6, n)
            right = (a-b)/(c+d) > .45
        elif name == "triple":
            right = (a-b)/c > .65
        else:
            right = a*b/c > .25
    elif name == "axis":
        right = a > .15
    elif name == "stress":
        # Correlated fields and signed denominators. Undefined routes left.
        a[:] = .7*b + np.sqrt(.51)*a
        u = features.random(n)
        b[u < .12] *= 1e-14
        b[u < .05] = 0.
        b[(.12 <= u) & (u < .2)] = np.nan
        a[features.random(n) < .08] = np.nan
        right = np.divide(a, b, out=np.full(n, np.nan), where=b != 0) > .2

    if name == "additive":
        logit = .8*a - .65*b + .55*c
    elif name in ("noise", "permuted"):
        logit = np.zeros(n)
    else:
        logit = np.where(right, 1.8, -1.8)
        if name == "segment":
            logit += .85*(2*segment - 1)

    p = 1./(1. + np.exp(-logit))
    if name == "permuted":
        # Derange each role separately. Every label comes from a distinct,
        # independent row. The individual Bayes probability given x_i is .5.
        noisy = labels.random(n) < 1./(1. + np.exp(np.where(a*b > 0, -1.8, 1.8)))
        idx = labels.permutation(n)
        y = np.empty(n, dtype=np.int64)
        y[idx] = noisy[np.roll(idx, 1)]
    else:
        y = (labels.random(n) < p).astype(np.int64)
    x = np.column_stack((x, extra.normal(size=(n, len(order)-x.shape[1]))))
    return Split(np.ascontiguousarray(x[:, order]), y, p, np.arange(offset, offset+n, dtype=np.int64))


def _synthetic(name, seed, small):
    width = (5 if name == "segment" else 4) if small else 20
    master = np.random.SeedSequence([254, SYNTH.index(name), seed])
    fields, tr, va, te, shift = master.spawn(5)
    order = np.random.default_rng(fields).permutation(width)
    index = np.argsort(order).tolist()
    truth, cuts = [], []
    for op, cols, t in _BOUNDARIES.get(name, ()):
        cols = [index[i] for i in cols]
        if op in ("prod", "radius", "prod_div"):
            cols[:2] = sorted(cols[:2])
        if op == "diff_sum":
            cols[2:] = sorted(cols[2:])
        truth.append((op, tuple(cols)))
        cuts.append(t)
    eligible = np.ones(width, dtype=bool)
    if name == "segment":
        eligible[index[4]] = False  # S is binary, never a numerator or denominator.
    return Dataset(
        _draw(name, tr, 1200, order, 0), _draw(name, va, 400, order, 1200),
        _draw(name, te, 1200, order, 1600), [f"x{j}" for j in range(width)],
        eligible, truth=tuple(truth), thresholds=tuple(cuts),
        segment=index[4] if name == "segment" else None,
        shift=_draw(name, shift, 1200, order, 2800, 1e4) if name == "ros" else None,
    )


_LOCAL = {
    "banknote": ("data_banknote_authentication.txt",
                 "d0539aaed2139ba7a587b3e34fb345ce503ff7d5d33dbf9912d8e195ce425cb9"),
    "wine": ("winequality-red.csv",
             "4a402cf041b025d4566d954c3b9ba8635a3a8a01e039005d97d6a710278cf05e"),
}


@lru_cache(maxsize=len(REAL))
def _source(name):
    """Only public bytes and fixed schema transformations, no fitting."""
    cats = ()
    if name in _LOCAL:
        filename, expected = _LOCAL[name]
        raw = (Path("data/public/transfer") / filename).read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256 for {filename}")
        if name == "wine":
            names = raw.splitlines()[0].decode().replace('"', '').split(";")[:-1]
            table = np.loadtxt(BytesIO(raw), delimiter=";", skiprows=1)
            y = table[:, -1] >= 6
        else:
            names = ["variance", "skewness", "curtosis", "entropy"]
            table = np.loadtxt(BytesIO(raw), delimiter=",")
            y = table[:, -1]
        X = table[:, :-1]
    else:
        source = _SOURCES["taiwan" if name == "credit" else name]
        raw = _download(source)
        header = raw.splitlines()[0].decode("utf-8-sig").split(",")
        drop = {"ID", "Monetary", "Attribute2"}
        cols = [j for j, field in enumerate(header[:-1]) if field not in drop]
        names = [header[j] for j in cols]
        if header[-1] != source.target:
            raise ValueError(f"Unexpected schema for {name}")
        X = np.loadtxt(BytesIO(raw), delimiter=",", skiprows=1, usecols=cols)
        target = np.loadtxt(BytesIO(raw), delimiter=",", skiprows=1, usecols=-1, dtype=str)
        if set(target) != {source.positive, source.negative}:
            raise ValueError(f"Unexpected labels for {name}")
        y = target == source.positive
        if name == "credit":
            cats = (1, 2, 3)
            names = ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE", "PAY_0",
                     *[f"PAY_{i}" for i in range(2, 7)],
                     *[f"BILL_AMT{i}" for i in range(1, 7)],
                     *[f"PAY_AMT{i}" for i in range(1, 7)]]
    eligible = np.ones(len(names), dtype=bool)
    if name == "credit":
        # Nominal codes and ordinal repayment status (including -2,-1) are
        # valid for axes, but meaningless as arithmetic operands.
        eligible[1:4] = False
        eligible[5:11] = False
    elif name == "ionosphere":
        eligible[0] = False
    if X.shape != (len(y), len(names)) or not np.isfinite(X).all():
        raise ValueError(f"Unexpected features for {name}")
    # Keep profiles together even at the lower precision used by some rivals.
    _, profile, sizes = np.unique(X.astype(np.float32), axis=0, return_inverse=True,
                                  return_counts=True)
    return X, y.astype(np.int64), names, eligible, cats, profile.ravel(), sizes


def _real(name, seed):
    X, y, names, eligible, cats, profile, sizes = _source(name)
    rng = np.random.default_rng([254, 100 + REAL.index(name), seed])
    order = rng.permutation(len(sizes))
    count = np.cumsum(sizes[order])
    n = min(len(y), 4000)
    edges = np.searchsorted(count, [3*n//5, 4*n//5, n], side="right")
    splits = []
    for group in np.split(order, edges)[:3]:
        idx = rng.permutation(np.flatnonzero(np.isin(profile, group))).astype(np.int64)
        if np.unique(y[idx]).size != 2:
            raise ValueError(f"Single class in {name}, seed {seed}")
        splits.append(Split(X[idx], y[idx], None, idx))
    return Dataset(*splits, list(names), eligible.copy(), cats)


if __name__ == "__main__":
    for key in REAL:
        X, _, names, mask, _, _, sizes = _source(key)
        print(key, X.shape, "profiles", len(sizes), "operands", int(mask.sum()))
