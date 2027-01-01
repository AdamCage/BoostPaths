"""Check shared field selection and deployed jumps without the histogram kernel."""

import numpy as np
import pytest

from boostpaths.energy_paths import EnergyBoost


def _contrasts(rows, right, g, h, reg, minimum):
    """Direct weighted inner products with the centered indicator in each node."""
    parts = {}
    for k, ix in rows.items():
        b = right[ix]
        if min(b.sum(), (~b).sum()) < minimum:
            continue
        q = np.average(b, weights=h[ix])
        u = b - q
        z = g[ix] @ u
        if abs(z) > 1e-12:
            parts[k] = (q, z, reg + h[ix] @ (u * u))
    return parts


def _maxima(qualities, history, tau):
    """Direct grid refinement of the objective, independent of the jump solver.

    With fixed weighted norm the best direction is proportional to z/d by
    Cauchy-Schwarz. The scale cannot exceed one since the penalty increases.
    """
    lo, hi = np.zeros_like(qualities), np.ones_like(qualities)
    for _ in range(9):
        scale = np.linspace(lo, hi, 33)
        cost = np.sqrt(history + qualities * scale**2) - np.sqrt(history)
        value = (2 * scale - scale**2) * qualities - 2 * tau * cost
        i = value.argmax(axis=0)
        j = np.arange(len(qualities))
        lo = scale[np.maximum(0, i - 1), j]
        hi = scale[np.minimum(32, i + 1), j]
    return value.max(axis=0)


def test_grouped_search_against_all_cuts_and_jump_optimality():
    rng = np.random.default_rng(255)
    x = rng.normal(size=(333, 6))
    x[:, 4] = np.round(x[:, 4])
    y = (x[:, 0] + 0.8 * x[:, 2] + x[:, 1] * x[:, 4] + rng.normal(size=len(x)) > 0.25)
    groups = [0, 1, 0, 2, 1, 3]
    clf = EnergyBoost(n_estimators=5, max_depth=4, max_bins=9, min_leaf=11,
                      l2=2.3, learning_rate=0.25, strength=0.65,
                      feature_fraction=1.0, penalty="energy", logit_l2=0.13)
    clf.fit(x, y.astype(int), groups=groups)
    energy = np.zeros(len(set(groups)))
    tau = clf.strength * np.sqrt(2 * np.log(len(energy)))
    assert clf.tau_ == pytest.approx(tau)
    cuts = {(j, t): x[:, j] > c for j, thresholds in enumerate(clf.thresholds_)
            for t, c in enumerate(thresholds)}
    fields = [groups[j] for j, _ in cuts]
    prior = np.log(y.mean() / (1 - y.mean()))
    logits = np.full(len(x), prior)
    stabilizer = clf.logit_l2 / np.sqrt(len(x))
    used = set()
    skipped_parent = changed_winner = False
    assert len(clf.rules_) == len(clf.values_) == clf.n_estimators
    for rules, values in zip(clf.rules_, clf.values_):
        p = 1 / (1 + np.exp(-logits))
        g = y - p - stabilizer * (logits - prior)
        h = p * (1 - p) + stabilizer
        assert values[0] == pytest.approx(clf.learning_rate * g.sum() / (h.sum() + clf.l2))
        rows = {0: np.arange(len(x))}
        for depth in range(clf.max_depth):
            if not rows:
                break
            parts = {key: _contrasts(rows, side, g, h, clf.l2, clf.min_leaf)
                     for key, side in cuts.items()}
            quality = np.array([sum(z*z/d for _, z, d in a.values())
                                for a in parts.values()], dtype=float)
            scores = _maxima(quality, energy[fields], tau)
            deployed = {k for k in rows if rules[k, 0] >= 0}
            if not deployed:
                assert scores.max() < 1e-9
                for k, ix in rows.items():
                    logits[ix] += values[k]
                break
            # Compare objective values, so equivalent thresholds can tie.
            j, t = rules[min(deployed), :2]
            key = (j, t)
            field = groups[j]
            used.add(j)
            assert deployed == parts[key].keys()
            skipped_parent |= len(deployed) < len(rows)
            changed_winner |= quality.max() > quality[list(cuts).index(key)] + 1e-7
            linear = squared = 0.0
            children = {}
            for k, ix in rows.items():
                if k not in deployed:
                    logits[ix] += values[k]
                    continue
                np.testing.assert_array_equal(rules[k], [j, t, j, t, 12])
                q, z, d = parts[key][k]
                left, right = 2*k + 1, 2*k + 2
                jump = (values[right] - values[left]) / clf.learning_rate
                linear += z * jump
                squared += d * jump**2
                for side, child in enumerate((left, right)):
                    target = values[k] + clf.learning_rate * (side - q) * jump
                    assert values[child] == pytest.approx(target, abs=1e-11, rel=1e-11)
                    take = ix[cuts[key][ix] == side]
                    if depth + 1 < clf.max_depth and len(take) >= 2 * clf.min_leaf:
                        children[child] = take
                    else:
                        logits[take] += values[child]
            norm = np.sqrt(energy[field] + squared)
            achieved = 2*linear - squared - 2*tau*(norm - np.sqrt(energy[field]))
            assert achieved == pytest.approx(scores.max(), abs=1e-9, rel=1e-10)
            # Stationarity at the deployed jumps is stricter than matching gain.
            for k, (_, z, d) in parts[key].items():
                jump = (values[2*k + 2] - values[2*k + 1]) / clf.learning_rate
                assert d * jump * (1 + tau / norm) == pytest.approx(z, abs=1e-9, rel=1e-10)
            energy[field] += squared
            rows = children
    assert {0, 2} <= used  # Two distinct columns share a field history.
    assert skipped_parent and changed_winner
    np.testing.assert_allclose(clf.energy_, energy, atol=1e-9, rtol=1e-10)
    np.testing.assert_allclose(clf.decision_function(x), logits, atol=1e-11, rtol=1e-11)


def test_first_use_below_threshold_stops_the_whole_level():
    x = np.arange(24, dtype=float).reshape(-1, 1)
    y = (x[:, 0] >= 12).astype(int)
    clf = EnergyBoost(n_estimators=3, max_depth=3, min_leaf=4, strength=10.0,
                      feature_fraction=1.0, penalty="energy").fit(x, y, groups=[0])
    assert clf.tau_ == pytest.approx(10 * np.sqrt(2 * np.log(2)))
    assert (clf.rules_[:, :, 0] < 0).all()
    np.testing.assert_array_equal(clf.energy_, [0.0])
    np.testing.assert_allclose(clf.decision_function(x), 0.0, atol=1e-12)
