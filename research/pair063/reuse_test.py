"""063 incremental pair-search checks, runnable directly with pytest."""

import numpy as np
import pytest
from reuse import (
    MODES,
    accumulate,
    best_split,
    bounds,
    codes,
    count_prefix,
    fit,
    prepare,
)
from scipy.special import expit


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("q", [15, 4095])
def test_histograms_and_cell_error_enclosures(seed, q):
    rng = np.random.default_rng(630901 + seed)
    x = rng.normal(size=(64, 6))
    x[:, 1] = x[:, 1] > 0
    x[:, 2] = np.round(x[:, 2])
    x[:, 3] = x[:, 2]
    x[:, 4] = 1
    x[:63, 5] = 10
    cuts, pairs, lens, mask = prepare(x)
    counts = count_prefix(mask, lens)
    hist = np.zeros((len(mask), 64, 2), np.int32)
    offset = rng.random((64, 2))
    previous = np.zeros((64, 2), np.int32)
    idx = np.empty(64, np.int64)
    diff = np.empty_like(previous)
    y = rng.integers(0, 2, 64).astype(float)
    z = np.zeros(64)
    for it in range(6):
        if it in (3, 4):
            offset = rng.random((64, 2))
        if it == 1:
            z[:10] += rng.normal(size=10)
        if it >= 3:
            z += rng.normal(size=len(z)) * (20 if it == 5 else 1)
        p = expit(z)
        g = p - y
        h = p * (1.0 - p)
        prev = previous.copy()
        changed = codes(g, h, y, q, offset, previous, idx, diff, True)
        np.testing.assert_array_equal(
            idx[:changed], np.flatnonzero(np.any(previous != prev, axis=1))
        )
        np.testing.assert_array_equal(diff[:changed], (previous - prev)[idx[:changed]])
        if it == 2:
            assert not changed
        assert np.max(np.abs(g - previous[:, 0] / q)) <= 1.0 / q + 1e-14
        assert np.max(np.abs(h - previous[:, 1] / (4 * q))) <= 0.25 / q + 1e-14
        accumulate(hist, mask, previous, idx, diff, changed, True)
        comparison = np.zeros_like(hist)
        accumulate(comparison, mask, previous, idx, diff, changed, False)
        np.testing.assert_array_equal(hist, comparison)
        for k, (a, b) in enumerate(pairs):
            nr, nc = lens[k]
            # Independent aggregation over raw rows, including degenerate cells.
            for j in range(2):
                direct = np.bincount(mask[k], weights=previous[:, j], minlength=64)
                np.testing.assert_array_equal(hist[k, :, j], direct)
            lo, hi = bounds(hist[k].copy(), counts[k], nr, nc, 1.0 / q, 0.25 / q)
            true_scores, quantized = [], []
            for r in range(nr):
                for c in range(nc):
                    cell = (x[:, a] > cuts[a, r]).astype(int) + 2 * (
                        x[:, b] > cuts[b, c]
                    )
                    for gs, hs, out in (
                        (g, h, true_scores),
                        (previous[:, 0] / q, previous[:, 1] / (4 * q), quantized),
                    ):
                        sg = np.bincount(cell, weights=gs, minlength=4)
                        sh = np.bincount(cell, weights=hs, minlength=4)
                        out.append(np.sum(sg**2 / (1.0 + sh)))
            assert lo - 1.0e-10 <= max(true_scores) <= hi + 1.0e-10
            score, r, c = best_split(hist[k].copy(), nr, nc, 1.0 / q, 0.25 / q)
            assert score == pytest.approx(max(quantized), abs=1.0e-11)
            assert score == pytest.approx(quantized[r * nc + c], abs=1.0e-11)


@pytest.mark.parametrize("kind", ["xor", "imbalanced", "continuous", "copied"])
def test_reference_and_integer_models(kind):
    rng = np.random.default_rng(630902)
    x = rng.standard_normal((97, 8))
    y = rng.integers(2, size=len(x))
    if kind == "xor":
        x = np.sign(x)
        y = (x[:, 0] * x[:, 1] > 0).astype(float)
    if kind == "imbalanced":
        y[:96] = 1
        y[-1] = 0
    if kind == "copied":
        x[:, 2:6] = x[:, :1]
        x[:, 6:] = 1.0
    models = {m: fit(x, y, m, seed=630903, trees=24) for m in MODES}
    for model in models.values():
        np.testing.assert_allclose(
            model.predict_path(x)[:, -1], model.logits, atol=1.0e-11
        )
        # Reconstruct the per-leaf exact Newton values regardless of search precision.
        z = np.full(len(y), model.init)
        for cols, cuts, leaves in zip(
            model.columns, model.cuts, model.leaves, strict=True
        ):
            ids = (x[:, cols[0]] > cuts[0]).astype(int) + 2 * (x[:, cols[1]] > cuts[1])
            p = expit(z)
            g = np.bincount(ids, weights=p - y, minlength=4)
            h = np.bincount(ids, weights=p * (1.0 - p), minlength=4)
            np.testing.assert_allclose(
                -0.04 * g / (1.0 + h), leaves, rtol=0.0, atol=1.0e-14
            )
            z += leaves[ids]
    for a, b in (
        ("fixed_delta", "fixed"),
        ("fresh_delta", "fresh"),
        ("bound4", "exact"),
        ("bound12", "exact"),
    ):
        for attr in ("columns", "cuts", "leaves", "logits", "scores"):
            np.testing.assert_array_equal(
                getattr(models[a], attr), getattr(models[b], attr)
            )
    if kind == "xor":
        np.testing.assert_array_equal(models["exact"].columns[0], [0, 1])


def test_reject_invalid():
    x = np.arange(128, dtype=float).reshape(32, 4)
    y = np.arange(32) % 2
    for value, target in (
        (x * 0, y),
        (x, np.full_like(y, 2)),
        (x * float("nan"), y),
        (x, y[:8]),
    ):
        with pytest.raises(ValueError):
            fit(value, target)
