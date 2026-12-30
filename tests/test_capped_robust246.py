"""Interface tests on hand-written trees, without any structural fitting."""
from itertools import product
from math import comb

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from boostpaths.angle_paths import AnglePath
from boostpaths.capped_paths import RelayBoost, robust
from boostpaths.capped_paths.model import compile_path, solve


def _parts(rows):
    """Direct truth table for the three synthetic tree components."""
    a, b, c, d = (rows > 0).T
    before = np.where(a, np.where(c, .125, -.5), .625) + .125 + np.where(b, .375, -.375)
    first = np.where(a, 0., np.where(b ^ c, 1.125, .125)-.625) + np.where(c & d, .75, -.375)-.125
    below = np.where(b ^ c, np.where(b & d, 1.375, .875)-1.125, np.where(d, .375, -.125)-.125)
    tail = np.where(a, 0., below) + np.where(c & d, 0., np.where(b, .125, -.875)+.375)
    return np.column_stack((before+first+tail, first, tail))


def _fixture():
    # Non-root XOR, a second pair below it and fields repeated along a path.
    path = AnglePath(mode="flat", n_estimators=3, max_depth=3)
    path.n_features_in_, path.n_estimators_, path.intercept_ = 4, 3, -.25
    path.classes_ = np.array(["down", "up"])
    path.thresholds_ = tuple(np.array([0.]) for _ in range(4))
    path.rules_ = np.full((3, 7, 5), -1, dtype=np.int32)
    path.rules_[0, 0] = 0, 0, 0, 0, 12
    path.rules_[0, 1] = 1, 0, 2, 0, 6
    path.rules_[0, 2] = 2, 0, 2, 0, 12
    path.rules_[0, 3] = 3, 0, 3, 0, 12
    path.rules_[0, 4] = 1, 0, 3, 0, 8
    path.rules_[1, 0] = 2, 0, 3, 0, 8
    path.rules_[1, 1] = 1, 0, 1, 0, 12
    path.rules_[2, 0] = 1, 0, 1, 0, 12
    path.values_ = np.zeros((3, 15))
    path.values_[0, :11] = [.25, .625, -.25, .125, 1.125, -.5, .125, -.125, .375, .875, 1.375]
    path.values_[1, :5] = [.125, -.375, .75, -.875, .125]
    path.values_[2, :3] = [0., -.375, .375]
    points = np.array(list(product([0., 1.], repeat=4)))
    validation = np.tile(points, (4, 1))
    y = np.random.default_rng(601).integers(0, 2, len(validation))
    parts = _parts(validation)
    raw = parts[:, 0]-.25
    design = np.column_stack((np.ones(len(y)), parts))
    theta, diagnosis = solve(raw, y, design)
    estimator = RelayBoost()
    estimator.original_, estimator.model_ = path, compile_path(path, theta)
    estimator.correction_, estimator.diagnostics_ = theta, diagnosis
    estimator.n_features_in_, estimator.classes_ = 4, path.classes_
    return estimator, validation, path.classes_[y], points[[2, 8, 11]], points[[0, 5, 12, 15, 3, 7]]


def _game(rows, ref):
    """Every hybrid input evaluated directly in the synthetic truth table."""
    game = [_parts(np.where((s >> np.arange(4)) & 1, rows, ref)) for s in range(16)]
    out = np.zeros((len(rows), 4, 3))
    for j in range(4):
        for s in range(16):
            if not s & (1 << j):
                out[:, j] += (game[s | (1 << j)]-game[s])/(4*comb(3, s.bit_count()))
    return out


def test_profile_uses_total_first_and_tail_games_for_each_reference():
    model, v, y, rows, refs = _fixture()
    original_values = model.original_.values_.copy()
    p = robust.profile(model, v, y, rows, refs)
    assert isinstance(p, robust.Profile)
    np.testing.assert_array_equal(p.raw, _parts(v)[:, 0]-.25)
    np.testing.assert_array_equal(p.labels, y == "up")
    np.testing.assert_array_equal(p.design, np.column_stack((np.ones(len(y)), _parts(v))))
    np.testing.assert_array_equal(p.theta, model.correction_)
    assert not np.shares_memory(p.theta, model.model_.correction_)
    np.testing.assert_array_equal(p.nominal, model.decision_function(refs))
    expected = np.stack([_game(rows, r) for r in refs])
    assert p.phi.shape == (len(refs), len(rows), 4, 3)
    np.testing.assert_allclose(p.phi, expected, rtol=0., atol=1.e-14)
    credits = p.contributions()
    assert credits.shape == (len(refs), len(rows), 4)
    for j, r in enumerate(refs):
        baseline, direct = model.explain(rows, reference=r)
        np.testing.assert_allclose(credits[j], direct, rtol=0., atol=1.e-14)
        np.testing.assert_allclose(baseline+credits[j].sum(1), model.decision_function(rows), atol=1.e-14)
    np.testing.assert_array_equal(model.original_.values_, original_values)


def test_profile_audit_witness_is_a_failure_in_the_compiled_game():
    model, v, y, rows, refs = _fixture()
    p = robust.from_path(model.original_, model.model_, v, y, rows, refs)
    radius, slack = .12, 1.e-5
    nominal = p.contributions()[:3].mean(axis=0)
    fixed = p.audit(fraction=radius, k=2, slack=slack)
    free = p.audit(fraction=radius, fixed=False, k=2, slack=slack)
    unchanged = p.audit(k=2, slack=slack)
    assert len(fixed) == len(free) == len(unchanged) == len(rows)
    assert any(a.upper < b.lower for a, b in zip(free, fixed))
    # The moment is frozen to the deployed logits. At a different correction
    # the very same two distributions need not have equal baseline means.
    changed_scores = compile_path(model.original_, fixed[0].correction).decision_function(refs)
    assert abs(fixed[0].weights @ changed_scores - changed_scores[:3].mean()) > 1.e-3
    for j, (a, b, c) in enumerate(zip(free, fixed, unchanged, strict=True)):
        assert a.lower <= b.upper and b.lower <= c.upper
        assert b.weights @ p.nominal == pytest.approx(p.nominal[:3].mean(), abs=1.e-12)
        np.testing.assert_array_equal(c.weights, [1./3]*3+[0.]*3)
        selected = np.argsort(-np.abs(nominal[j]), kind="stable")[:2]
        for result in (a, b, c):
            i, other = result.selected, result.challenger
            assert i in selected and other not in selected and result.direction in (-1, 1)
            weights = result.weights
            assert weights.min() >= -1.e-15 and weights.max() <= 1./3+1.e-15
            assert weights.sum() == pytest.approx(1., abs=1.e-13)
            assert np.abs(weights-c.weights).sum()/2 <= radius+1.e-13
            changed = compile_path(model.original_, result.correction)
            credits = np.stack([changed.explain(rows[j:j+1], reference=r)[1][0] for r in refs])
            mean = weights @ credits
            sign = 1 if nominal[j, i] >= 0. else -1
            gap = sign*mean[i] - result.direction*mean[other] - slack
            assert gap == pytest.approx(result.gap, abs=1.e-12) and gap <= 1.e-12
            raw = changed.decision_function(v)
            ridge = .5*np.dot([16., 16., 64., 64.], result.correction**2)
            loss = np.logaddexp(0., np.where(y == "up", -raw, raw)).sum() + ridge
            cost = loss - model.diagnostics_["cost"]
            assert result.lower-1.e-10 <= cost <= result.upper+1.e-10


def test_profile_guards_and_lower_level_compiled_agreement():
    model, v, y, rows, refs = _fixture()
    args = v, y, rows, refs
    with pytest.raises(NotFittedError):
        robust.profile(RelayBoost(), *args)
    for mode in ("raw", "global"):
        model.calibration = mode
        with pytest.raises(ValueError, match="RelayBoost"):
            robust.profile(model, *args)
    model.calibration = "relay"
    with pytest.raises(ValueError):
        robust.profile(model, v, y, rows, refs[:-1])
    with pytest.raises(ValueError):
        robust.profile(model, v, y, rows[:, :-1], refs)
    with pytest.raises(ValueError):
        robust.profile(model, v, np.full(len(v), "unknown"), rows, refs)
    with pytest.raises(ValueError, match="Different calibration"):
        robust.profile(model, v, np.where(y == "up", "down", "up"), rows, refs)
    with pytest.raises(ValueError):
        robust.from_path(model.original_, compile_path(model.original_, [0., 0.]), *args)
    model.model_.intercept_ += .2
    with pytest.raises(ValueError, match="Compiled model"):
        robust.from_path(model.original_, model.model_, *args)
