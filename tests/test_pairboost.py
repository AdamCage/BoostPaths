"""063. Independent exhaustive oracle, projection and estimator tests."""

from itertools import combinations

import numpy as np
import pytest
from scipy.special import expit
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from boostpaths.pair_kernel import components, search
from boostpaths.pairboost import (
    MODES,
    PairBoost,
    boundaries,
    calibrate,
    encode,
    features,
    gate_paths,
    oof,
    paths,
    raw_weights,
    schedule,
)


@pytest.mark.parametrize("p", range(1, 38))
def test_walecki_cover(p):
    period = (p + 1) // 2
    edges, spare = schedule(p, period * 3, 181)
    all_pairs = set(combinations(range(p), 2))
    for j in range(3):
        part = edges[j * period : (j + 1) * period]
        assert set(map(tuple, part.reshape(-1, 2))) == all_pairs
    for t, block in enumerate(edges):
        assert len(set(map(tuple, block))) == p - 1
        if p > 2 and t:
            assert tuple(spare[t]) in all_pairs - set(map(tuple, block))
        else:
            assert (spare[t] == -1).all()


@pytest.mark.parametrize("seed", range(10))
def test_projected_component(seed):
    rng = np.random.default_rng(seed)
    g, h = rng.normal(size=4), rng.uniform(0.0, 8.0, size=4)
    a, i = components(g, h)
    basis = np.array([[1.0, 0, 0], [1, 1, 0], [1, 0, 1], [1, 1, 1]])
    d = np.diag(h + 1.0)
    reg = np.linalg.solve(basis.T @ d @ basis, -basis.T @ g)
    np.testing.assert_allclose(a, basis @ reg, atol=1.0e-13)
    np.testing.assert_allclose(basis.T @ d @ i, 0.0, atol=1.0e-13)
    np.testing.assert_allclose(a + i, -g / (1.0 + h), atol=1.0e-13)


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize(
    "greedy,remember", [(False, False), (False, True), (True, False)]
)
def test_oracle(seed, greedy, remember):
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(51, 5))
    raw[:, 1] = np.sign(raw[:, 1])
    raw[:, 2] = np.round(raw[:, 2])
    if seed % 3 == 0:
        raw[:, 4] = raw[:, 0]
    active, cuts = boundaries(raw, 8)
    x = encode(raw, active, cuts)
    widths = np.array([len(c) + 1 for c in cuts])
    y = rng.integers(2, size=len(raw))
    prob = expit(rng.normal(size=len(raw)))
    g, h = prob - y, prob * (1.0 - prob)
    edges, spare = schedule(len(active), 7, seed)
    prev = tuple(edges[1, 0])

    def value(indices):
        sg = np.bincount(indices, weights=g)
        sh = np.bincount(indices, weights=h)
        return (sg**2 / (sh + 1.0)).sum()

    best = value(np.zeros(len(y), dtype=int))
    idx = (-1, -1, 0, 0)
    count = 0
    for j, c in enumerate(cuts):
        for k, threshold in enumerate(c):
            z = value((raw[:, active[j]] > threshold).astype(int))
            count += 1
            if z > best + 1.0e-12:
                idx, best = (j, -1, k, 0), z
    start, _, cut, _ = idx
    if greedy:
        selected = [(start, j) for j in range(len(active)) if start >= 0 and j != start]
    else:
        selected = list(map(tuple, edges[3]))
        selected.append(prev if remember and prev not in selected else tuple(spare[3]))
    for a, b in selected:
        for u in [cut] if greedy else range(len(cuts[a])):
            for v in range(len(cuts[b])):
                ids = (raw[:, active[a]] > cuts[a][u]) + 2 * (
                    raw[:, active[b]] > cuts[b][v]
                )
                z = value(ids)
                count += 1
                if z > best + 1.0e-12:
                    idx, best = (a, b, u, v), z
    ans = search(x, widths, g, h, edges[3], *prev, spare[3], remember, greedy)
    assert ans[:4] == idx
    assert ans[4] == pytest.approx(best, abs=1.0e-11)
    assert ans[5:] == (count, len(selected))


@pytest.mark.parametrize("mode", MODES)
def test_cross_fit(mode):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(80, 7))
    y = rng.integers(2, size=80).astype(float)
    cv = list(StratifiedKFold(3, shuffle=True, random_state=21).split(x, y))
    obj = clone(PairBoost(seed=42, rounds=10, mode=mode))
    obj.fit(x, y, folds=cv)
    parts = oof(x, y, cv, 42, rounds=10)
    expected = calibrate(parts, y, mode)
    np.testing.assert_allclose(obj.coef_, expected, atol=1.0e-10)
    pair = paths(x, y, 42 + 24576, rounds=10)
    gate = gate_paths(x, y, 42 + 24576)
    design = features(pair, gate, x)
    np.testing.assert_allclose(obj.raw_margin(x), design @ raw_weights(mode)[:3])
    np.testing.assert_allclose(
        obj.decision_function(x), design @ expected[:3] + expected[3]
    )
    assert np.all(np.diff(np.stack([path.trace[:, 4] for path in pair])) <= 1.0e-12)
    np.testing.assert_allclose(obj.predict_proba(x).sum(axis=1), 1.0)


def test_validation_and_constant():
    x = np.arange(100, dtype=float)[:, None]
    y = np.zeros(100)
    y[-2:] = 1.0
    m = PairBoost().fit(x, y)
    assert m.fallback_
    np.testing.assert_allclose(m.predict_proba(x)[:, 1], 2.5 / 101)
    with pytest.raises(ValueError):
        m.predict([1.0])
    with pytest.raises(ValueError):
        PairBoost(bins=1).fit(x, y)
    with pytest.raises(ValueError):
        PairBoost().fit(x, np.full(100, 0.5))
    with pytest.raises(ValueError):
        PairBoost().fit(x * np.nan, y)
    for data in [x, np.ones_like(x)]:
        m = PairBoost(mode="Pair", rounds=8).fit(data, np.arange(100) % 2)
        assert np.isfinite(m.decision_function(data)).all()
        assert (m.predict_components(data)[:, 2] == 0.0).all()


def test_no_validation_label_leakage():
    r = np.random.default_rng(901)
    x = r.normal(size=(120, 12))
    y = r.integers(2, size=120).astype(float)
    splits = list(StratifiedKFold(3, shuffle=True, random_state=7).split(x, y))
    z = oof(x, y, splits, 77, rounds=8)
    v = splits[0][1]
    y[v] = 1 - y[v]
    zz = oof(x, y, splits, 77, rounds=8)
    np.testing.assert_array_equal(z[v], zz[v])
    with pytest.raises(ValueError):
        PairBoost().fit(x, y, folds=splits[:2])
