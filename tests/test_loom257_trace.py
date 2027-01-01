"""Compare the full numerical trace and its compact offline reconstruction."""

from copy import deepcopy
from math import sqrt

import numpy as np
import pytest

from boostpaths.loom_paths import LoomBoost
from research.loom257 import proof, run, trace


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_direct_solver_matches_dense_and_compressed_optima(seed):
    rng = np.random.default_rng(seed)
    p = 5
    parents = rng.integers(p, size=(100, 2))
    gains = rng.uniform(0, 3, size=len(parents))**2
    gains[:3] = 0
    tau = 0.1 * seed
    offers, buckets = [], {}
    for (i, j), gain in zip(parents.tolist(), gains, strict=True):
        weights = [0.] * p
        weights[i] += 0.5
        weights[j] += 0.5
        offers.append((sqrt(gain), weights))
        buckets.setdefault((min(i, j), max(i, j)), []).append(float(gain))
    parts = [[i, j, len(v), sum(v)] for (i, j), v in sorted(buckets.items())]
    value, residual, _ = trace.joint(gains, parents, p, tau)
    assert 0 <= residual <= 1e-22
    lo, hi = trace._bounds(value, residual, gains.sum())
    oracle, _ = proof.joint(offers, p, 2*tau, tau)
    assert lo <= oracle <= hi
    assert lo <= trace._compressed(parts, p, tau) <= hi


def test_equal_cycle_analytic_solution_and_singleton():
    # A balanced cycle gives identical final roots for equal inputs.
    parents = np.array([[0, 1], [1, 2], [2, 0]] * 25)
    tau = 0.4
    value, _, _ = trace.joint(np.full(len(parents), 0.02), parents, 3, tau)
    expected = 3 * proof.solve(sqrt(25 * 0.02), 2*tau, tau)[1]
    assert value == pytest.approx(expected, abs=1e-13)
    # Repeated original IDs carry full weight, including with unused fields.
    value, _, _ = trace.joint([0.25, 3.75], [[1, 1], [1, 1]], 3, tau)
    assert value == pytest.approx(proof.solve(2., 2*tau, tau)[1], abs=1e-13)
    assert trace.joint([], np.empty((0, 2), int), 2, tau) == (0., 0., 1)


def test_trace_matches_trained_pair_model_and_detects_tampering():
    rng = np.random.default_rng(42)
    cats = rng.integers(10, size=(1400, 2))
    cats[:800, 1] = cats[:800, 0]
    x = np.column_stack((cats, rng.normal(size=(len(cats), 2))))
    y = (x[:, 0] == x[:, 1]).astype(int)
    model = LoomBoost(n_estimators=5, max_depth=3, feature_fraction=1.).fit(x, y, cats=[0, 1])
    path = dict(params=model.get_params(), digest="a" * 64)
    structure = run.structure(model)
    row = trace.record(("test", 0, 0), model, structure, path["digest"])
    trace._check(row, path, structure, 4)
    assert row["uses"] > 0
    assert row["score"] <= row["joint_upper"] and row["joint_lower"] <= row["projected"] + 1e-9
    totals = trace.summary([row, row])
    assert totals["paired_ratio"] == totals["ratio"] == row["ratio"]
    assert totals["levels"] == 2 * row["levels"] and totals["paired_paths"] == 2
    for key in ("digest", "validation", "relaxed", "distance", "ratio", "joint_upper"):
        with pytest.raises(ValueError):
            trace._check(dict(row, **{key: None}), path, structure, 4)
    for key in ("joint", "uses", "residual"):
        with pytest.raises(ValueError):
            trace._check(dict(row, **{key: row[key] + 1}), path, structure, 4)
    edited = deepcopy(row)
    edited["parts"][0][3] += 0.1
    with pytest.raises(ValueError):
        trace._check(edited, path, structure, 4)


@pytest.mark.parametrize("gains, parents", [([-1.], [[0, 0]]), ([1.], [[-1, 0]]),
                                           ([1.], [[0, 2]]), ([1.], [[0.5, 0.5]]),
                                           ([np.inf], [[0, 1]]), ([1., 2.], [[0, 1]])])
def test_reject_invalid_offers(gains, parents):
    with pytest.raises(ValueError):
        trace.joint(gains, parents, 2, 0.2)
