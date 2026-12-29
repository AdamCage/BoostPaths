"""Independent checks for the fixed, cheaper controls of experiment 065."""

import importlib
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from sklearn.model_selection import StratifiedKFold

from boostpaths.autopair import combine
from boostpaths.prefixpair import PrefixPairBoost, pilots


@pytest.fixture
def study(monkeypatch):
    folder = Path(__file__).resolve().parents[1] / "research" / "decision065"
    monkeypatch.syspath_prepend(str(folder))
    return importlib.import_module("controls65")


def sample(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n + 11, 6))
    x[:, 2] = np.sign(x[:, 2])
    x[:, -1] = 2.0
    y = (x[:n, 0] + x[:n, 1] * x[:n, 2] + rng.normal(size=n) > 0).astype(float)
    cv = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(x[:n], y))
    return x[:n], y, cv, x[n:]


@pytest.mark.parametrize("name,policy", [("Fresh", "fresh"), ("Always", "coverage")])
@pytest.mark.parametrize("n,seed", [(64, 154), (128, 79)])
def test_forced_policy_matches_both_pilots_bitwise(study, name, policy, n, seed):
    x, y, folds, query = sample(n, seed)
    ref = PrefixPairBoost(seed=seed, policy=policy).fit(x, y, folds=folds)
    m = study.fit(name, x, y, iter(folds), seed)
    assert m.policy_ == ref.policy_ == policy
    assert (m.replay_, m.rho_, m.agreement_) == (ref.replay_, ref.rho_, ref.agreement_)
    assert m.coef_.tobytes() == ref.coef_.tobytes()
    assert (
        m.decision_function(query).tobytes() == ref.decision_function(query).tobytes()
    )


@pytest.mark.parametrize(
    "name,policy,smooth",
    [
        ("Fresh", "fresh", True),
        ("Always", "coverage", True),
        ("NoPair", "off", True),
        ("GateBlend", "off", False),
    ],
)
def test_three_oof_fits_one_refit_only_required_components(
    study, monkeypatch, name, policy, smooth
):
    seed = 43
    x, y, folds, q = sample(64, seed)
    gate = Mock(wraps=study.gate_paths)
    pairs = Mock(wraps=study.paths)
    kernel = Mock(wraps=study.RankSmoother.fit)
    monkeypatch.setattr(study, "gate_paths", gate)
    monkeypatch.setattr(study, "paths", pairs)
    monkeypatch.setattr(study.RankSmoother, "fit", kernel)
    m = study.fit(name, x, y, folds, seed)
    assert np.isfinite(m.decision_function(q)).all()
    assert m.policy_ == policy
    assert gate.call_count == 4
    assert kernel.call_count == (4 if smooth else 0)
    assert pairs.call_count == (4 if policy != "off" else 0)
    for k, train in enumerate([a for a, _ in folds] + [np.arange(len(y))]):
        for spy in (gate, kernel, pairs):
            if spy.call_count:
                call = spy.call_args_list[k]
                np.testing.assert_array_equal(call.args[0], x[train])
                np.testing.assert_array_equal(call.args[1], y[train])
                if spy is not kernel:
                    assert call.args[2] == seed + k * 8192
                if spy is pairs:
                    assert call.args[3] == policy and call.kwargs == {"members": 2}


@pytest.mark.parametrize("name,smooth", [("NoPair", True), ("GateBlend", False)])
def test_unpaired_agreement_and_restricted_calibration(study, name, smooth):
    seed = 77
    x, y, folds, q = sample(64, seed)
    xx = pilots(x, y, folds, seed)
    m = study.fit(name, x, y, folds, seed)
    z = 0.8 * xx[:, 1] + 0.2 * xx[:, 6] if smooth else xx[:, 1]
    score = np.sqrt(len(y)) * np.corrcoef(y, z)[0, 1]
    rho = np.clip(score / 4, 0, 1)
    assert m.agreement_ == pytest.approx(score)
    assert m.rho_ == pytest.approx(rho)
    design = xx[:, [1, 2, 3, 6]].copy()
    design[:, 0] = (1 - rho) * xx[:, 0] + rho * xx[:, 1]
    expected = combine(design, y, paired=False, smooth=smooth)
    np.testing.assert_allclose(m.coef_, expected, rtol=0, atol=2.0e-7)
    assert not m.paths_ and (m.smoother_ is not None) == smooth
    assert not m.coef_[1 : 3 if smooth else 4].any()
    assert not m.predict_components(q)[:, 1 : 3 if smooth else 4].any()
    a, b = np.mean([p.margins(q, (64, 512)) for p in m.anchor_], axis=0).T
    pred = ((1 - rho) * a + rho * b) * expected[0] + expected[-1]
    if smooth:
        pred += m.smoother_.margin(q) * expected[3]
    np.testing.assert_allclose(m.decision_function(q), pred, rtol=0, atol=2.0e-6)


def test_rare_class_and_invalid_settings(study):
    x, y, folds, q = sample(64, 55)
    for name in ("Fresh", "Always", "NoPair", "GateBlend"):
        m = study.fit(name, x, (np.arange(len(y)) < 2).astype(float), [], 99)
        assert m.fallback_ and m.policy_ == "off" and not m.replay_
        np.testing.assert_allclose(m.decision_function(q), np.log(2.5 / 62.5))
    with pytest.raises(ValueError):
        study.fit("unknown", x, y, folds, 99)
    with pytest.raises(ValueError):
        study.fit("Fresh", x, y, folds, -1)
    with pytest.raises(ValueError):
        study.fit("GateBlend", x, y, folds[:2], 99)
