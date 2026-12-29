"""Independent checks for the family-wise guard in study 065."""

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "research" / "decision065")
)
from guard65 import certified, guarded, margin, mgf_bound


@pytest.mark.parametrize("seed", range(5))
def test_upper_bound_against_bernstein_product(seed):
    rng = np.random.default_rng(seed)
    axis = rng.integers(0, 5, 21)
    f = rng.normal(size=len(axis))
    r = f.copy()
    for b in np.unique(axis):
        r[axis == b] -= r[axis == b].mean()
    r /= np.linalg.norm(r)
    for t in (1.0, 4.0, 8.0, 12.0):
        bound = mgf_bound(t, r, axis, 5)
        for _ in range(40):
            p = rng.random(5)[axis]
            for sign in (-1, 1):
                exact = np.log(
                    p * np.exp(sign * t * r) + (1 - p) * np.exp(-sign * t * r)
                ).sum()
                assert bound >= exact - 1.0e-12
        z = rng.integers(2, size=len(axis)).astype(float)
        cost = t * t / 2
        expected = min(
            [t]
            + [(cost + mgf_bound(s * t, r, axis, 5)) / (s * t) for s in (1.0, 1.3, 1.7)]
        )
        score = abs(r @ (2 * z - 1))
        assert margin(f, z, axis, 5, cost, False) == pytest.approx(score - t)
        assert margin(f, z, axis, 5, cost, True) == pytest.approx(score - expected)


def test_all_binary_labels_one_axis_null():
    x = np.array([[0, 0, 1, 1] * 3, [0, 1, 0, 1] * 3], dtype=np.uint8)
    width = np.array([2, 2])
    labels = np.array(list(itertools.product([0.0, 1.0], repeat=12)))
    success = []
    for y in labels:
        a = certified(x, width, y, 0, 1, 0, 0, False)
        b = certified(x, width, y, 0, 1, 0, 0, True)
        assert not a or b
        success.append(b)
    assert 0 < sum(success) < len(labels)
    for col in x:
        for p, q in itertools.product((0.01, 0.2, 0.5, 0.75, 0.99), repeat=2):
            probs = np.where(col, p, q)
            mass = np.where(labels, probs, 1 - probs).prod(axis=1)
            assert mass.sum() == pytest.approx(1.0)
            assert mass[success].sum() <= 0.05 + 1.0e-14


def test_residual_with_zero_norm_never_passes():
    axis = np.arange(6)
    assert margin(axis.astype(float), axis % 2, axis, 6, 3.0, True) < 0


def test_replay_search_uses_optional_slot():
    rng = np.random.default_rng(16)
    x = rng.choice([-1.0, 1.0], size=(128, 12))
    y = (x[:, 0] * x[:, 1] > 0).astype(float)
    models = guarded(x, y, 79)
    for path in models:
        assert path.trace[:, 9].sum() > 0
        assert np.all(path.trace[:, 9] <= path.trace[:, 8])
        assert path.trace[0, 8] == 0
        assert np.all(np.diff(path.trace[:, 4]) < 1.0e-12)
