"""Independent checks for the 066 SignalPairBoost decision and refit protocol."""

import csv
import gzip
import importlib
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.optimize import root
from scipy.special import expit
from sklearn.base import clone, is_classifier
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.utils import get_tags

from boostpaths import signalpair as sp
from boostpaths.signalpair import SignalPairBoost

HERE = Path(__file__).resolve().parents[1] / "research" / "signal066"


def sample(seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(64, 7))
    y = (x[:, 0] + 0.5 * x[:, 1] * x[:, 2] + 1.5 * rng.normal(size=64) > 0).astype(
        float
    )
    cv = list(StratifiedKFold(3, shuffle=True, random_state=51).split(x, y))
    return x, y, cv, rng.normal(size=(13, 7))


def prior(y):
    return np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5))


def calibration_oracle(y, cv):
    # Work in the natural gate and kernel weights instead of scale and kernel.
    s = np.sqrt(len(y)) * np.corrcoef(y, 0.7 * cv[:, 1] + 0.3 * cv[:, 2])[0, 1]
    rho = np.clip((s - 1) / 4, 0, 1)
    v = np.clip(s / 6, 0, 1)
    alpha = 0.5 + 0.625 * v
    k0 = (0.3 + 0.15 * v) * alpha
    g = (1 - rho) * cv[:, 0] + rho * cv[:, 1]
    h = cv[:, 2]
    b = prior(y)

    def gradient(w):
        a, k, u = w
        err = expit(b + a * g + k * h + u) - y
        drift = a + k - alpha
        return np.array([g @ err, h @ err, err.sum()]) + 16 * np.array(
            [drift, drift + k - k0, u]
        )

    pre = root(gradient, np.zeros(3), tol=1.0e-11).x
    np.testing.assert_allclose(gradient(pre), 0, rtol=0, atol=1.0e-8)
    base = np.array([max(0.0, pre[0]), max(0.0, pre[1]), b + pre[2]])
    residual = y - expit(g * base[0] + h * base[1] + base[2])
    step = []
    for d, cap in [(cv[:, 3] - g, base[0]), (cv[:, 4], 1.0)]:
        std = np.linalg.norm(d) / 2
        step.append(np.clip((residual @ d - std) / (std**2 + 4), 0, cap))
    return base, np.array(step), s, rho, alpha, pre


@pytest.mark.parametrize("seed,k", [(0, 0.4), (1, -0.9), (4, 0.4)])
def test_stationarity_before_clipping_and_two_separate_steps(seed, k):
    rng = np.random.default_rng(seed)
    c = rng.normal(size=(64, 5))
    y = (
        0.7 * c[:, 1] + k * c[:, 2] + c[:, 3] + 0.65 * c[:, 4] + rng.normal(size=64)
        > 0.4
    ).astype(float)
    ref = calibration_oracle(y, c)
    base, step, s, rho, alpha = sp.calibration(y, c)
    np.testing.assert_allclose(base, ref[0], rtol=0, atol=1.0e-8)
    np.testing.assert_allclose(step, ref[1], rtol=0, atol=1.0e-8)
    assert (s, rho, alpha) == pytest.approx(ref[2:5])
    if k < 0:
        assert ref[-1][1] < 0 and base[1] == 0
    if seed == 4:
        assert step[0] == base[0] > 0
    if seed == 0:
        assert min(ref[-1][:2]) > 0 and min(step) > 0


def interaction_rows(path, x, t):
    # Evaluate a single tree directly using original floating-point columns.
    a, b, u, v = path.splits[t]
    left = x[:, path.active[a]] > path.cuts[a][u]
    right = x[:, path.active[b]] > path.cuts[b][v]
    return path.values[t, 1, left.astype(int) + 2 * right]


def hand_gains(train, query, labels, ref, pair):
    energy = defaultdict(float)
    contributions = defaultdict(lambda: np.zeros(len(query)))
    for path in pair:
        for t, (a, b) in enumerate(path.columns()):
            if b < 0:
                continue
            key = tuple(sorted((int(a), int(b))))
            score = np.mean(interaction_rows(path, train, t) ** 2)
            if score > 0:
                energy[key] += score
            contributions[key] += interaction_rows(path, query, t) / len(pair)
    gains = {}
    for key in sorted(energy, key=lambda k: (-energy[k], k))[:8]:
        d = contributions[key]
        gains[key] = d @ (labels - expit(ref)) - d @ d / 8
    return gains


def raw_columns(block, query, b):
    gate, kernel, pair = block
    g = np.mean([p.margins(query, (128, 512)) for p in gate], axis=0) - b
    u = np.mean([path.predict_parts(query) for path in pair], axis=0)
    return np.column_stack((g, kernel.margin(query) - b, u[:, 0] - b, u[:, 1]))


def test_training_only_shortlist_fold_gains_and_full_refit(monkeypatch):
    x, y, cv, query = sample()
    train = sp.fit_block
    blocks = []

    def record(*args):
        fitted = train(*args)
        blocks.append(fitted)
        return fitted

    monkeypatch.setattr(sp, "fit_block", record)
    verify = Mock(wraps=sp.evidence)
    final = Mock(wraps=sp.paths_validated)
    monkeypatch.setattr(sp, "evidence", verify)
    monkeypatch.setattr(sp, "paths_validated", final)
    m = SignalPairBoost(seed=106).fit(x, y, folds=iter(cv))
    assert m.active_ and len(blocks) == 4 and verify.call_count == 3
    expected = defaultdict(float)
    oof = np.empty((len(x), 5))
    for k, (a, v) in enumerate(cv):
        b = prior(y[a])
        oof[v] = raw_columns(blocks[k], x[v], b)
        ref = 0.7 * oof[v, 1] + 0.3 * oof[v, 2] + b
        pair, q, labels, logits = verify.call_args_list[k].args
        assert pair is blocks[k][2]
        np.testing.assert_array_equal(q, x[v])
        np.testing.assert_array_equal(labels, y[v])
        np.testing.assert_allclose(logits, ref, rtol=0, atol=1.0e-13)
        gains = hand_gains(x[a], x[v], y[v], ref, pair)
        for key, val in gains.items():
            expected[key] += val
    assert len(expected) <= 24
    assert m.gains_ == pytest.approx(dict(expected), abs=1.0e-11, rel=0)
    approved = {key for key, score in expected.items() if score > np.log(2)}
    assert m.approved_ == approved == {(1, 2)}
    assert final.call_count == 1 and final.call_args.args[3] == approved
    assert m.repeat_count_ > 0
    for path in m.paths_:
        for t, key in enumerate(path.columns()[:-1]):
            assert path.trace[t + 1, 8] == int(tuple(sorted(key)) in approved)
    base, step, s, rho, alpha, _ = calibration_oracle(y, oof)
    assert (m.agreement_, m.rho_, m.alpha_) == pytest.approx((s, rho, alpha))
    coeff = [base[0] - step[0], base[1], *step, base[2]]
    np.testing.assert_allclose(m.coef_, coeff, atol=1.0e-8, rtol=0)
    z = raw_columns(blocks[-1], query, prior(y))
    g = (1 - rho) * z[:, 0] + rho * z[:, 1]
    raw = np.column_stack((g, z[:, 2:]))
    np.testing.assert_allclose(m.predict_components(query), raw, atol=1.0e-12, rtol=0)
    np.testing.assert_allclose(
        m.decision_function(query), raw @ coeff[:-1] + coeff[-1], atol=5.0e-8, rtol=0
    )


def test_validation_outcomes_can_change_evidence_but_not_own_predictions(monkeypatch):
    x, y, cv, _ = sample()
    alternate = y.copy()
    alternate[cv[0][1]] = 1 - alternate[cv[0][1]]
    seen = []
    compute = sp.evidence

    def capture(*args):
        seen.append(compute(*args))
        return seen[-1]

    monkeypatch.setattr(sp, "evidence", capture)
    rows, _ = sp.inner_fit(x, y, 106, cv, "auto")
    other, _ = sp.inner_fit(x, alternate, 106, cv, "auto")
    np.testing.assert_array_equal(rows[cv[0][1]], other[cv[0][1]])
    assert seen[0].keys() == seen[3].keys()
    assert any(seen[0][k][0] != seen[3][k][0] for k in seen[0])


@pytest.mark.parametrize(
    "policy,inner,last",
    [
        ("auto", "local", "validated"),
        ("fresh", "fresh", "fresh"),
        ("coverage", "coverage", "coverage"),
        ("off", "off", "off"),
        ("local", "local", "local"),
        ("final_fresh", "local", "fresh"),
        ("final_always", "local", "coverage"),
    ],
)
def test_exact_component_cost_and_no_extra_pilot(monkeypatch, policy, inner, last):
    x, y, cv, q = sample()
    calls = []
    for obj, key in [
        (sp, "paths_local"),
        (sp, "paths_validated"),
        (sp, "paths"),
        (sp, "gate_paths"),
        (sp.WeightedRanks, "fit"),
    ]:
        original = getattr(obj, key)

        def record(*args, _f=original, _key=key, **kwargs):
            kind = {
                "paths": "fresh",
                "paths_validated": "validated",
                "gate_paths": "gate",
                "fit": "kernel",
            }.get(_key)
            if _key == "paths_local":
                kind = "coverage" if "fixed" in kwargs else "local"
                if kind == "coverage":
                    mask = kwargs["fixed"]
                    assert (
                        mask.shape == (2, 128)
                        and not mask[:, 0].any()
                        and mask[:, 1:].all()
                    )
            if kind == "fresh":
                assert args[3] == "fresh" and kwargs["members"] == 2
            calls.append((kind, args))
            return _f(*args, **kwargs)

        monkeypatch.setattr(obj, key, record)
    verify = Mock(wraps=sp.evidence)
    monkeypatch.setattr(sp, "evidence", verify)
    m = SignalPairBoost(seed=106, policy=policy).fit(x, y, folds=cv)
    assert np.isfinite(m.decision_function(q)).all()
    assert m.active_ == (policy != "off")
    assert verify.call_count == (3 if policy == "auto" else 0)
    assert len(m.paths_) == (0 if last == "off" else 2)
    if last == "coverage":
        assert m.permits_ == 254
    for k, tr in enumerate([a for a, _ in cv] + [np.arange(len(y))]):
        expected = inner if k < 3 else last
        group = ["gate", "kernel"] + ([expected] if expected != "off" else [])
        got = calls[: len(group)]
        del calls[: len(group)]
        assert sorted(name for name, _ in got) == sorted(group)
        for name, args in got:
            np.testing.assert_array_equal(args[0], x[tr])
            np.testing.assert_array_equal(args[1], y[tr])
            if name != "kernel":
                assert args[2] == 106 + 8192 * k
    assert not calls


def test_strict_gain_threshold_is_separate_from_activation(monkeypatch):
    x, y, cv, _ = sample()
    c, _ = sp.inner_fit(x, y, 106, cv, "auto")
    g = np.log(2.0)
    fake = {(0, 1): g, (1, 2): np.nextafter(g, np.inf), (1, 3): g - 1.0e-10}
    monkeypatch.setattr(sp, "inner_fit", lambda *a: (c, fake))
    m = SignalPairBoost(seed=106).fit(x, y, folds=cv)
    assert m.active_ and m.approved_ == {(1, 2)}


def test_sklearn_classifier_repeated_fit_and_rare_class_cleanup():
    x, y, cv, q = sample()
    m = SignalPairBoost(seed=106)
    assert is_classifier(m) and not get_tags(m).classifier_tags.multi_class
    with pytest.raises(NotFittedError):
        m.decision_function(q)
    assert m.fit(x, y, folds=cv) is m and m.active_
    copy = clone(m)
    assert copy.get_params() == {"seed": 106, "policy": "auto"}
    np.testing.assert_array_equal(
        copy.fit(x, y, folds=cv).decision_function(q), m.decision_function(q)
    )
    p = expit(m.decision_function(q))
    np.testing.assert_allclose(m.predict_proba(q), np.column_stack([1 - p, p]))
    np.testing.assert_array_equal(m.predict(q), p > 0.5)
    scores = cross_val_score(
        m, x, y, cv=cv, scoring="neg_log_loss", error_score="raise"
    )
    assert np.isfinite(scores).all() and max(scores) <= 0
    with pytest.raises(ValueError):
        m.predict(q[:, :-1])
    for count in (0, 2, 62, 64):
        m.fit(x, np.arange(len(y)) < count, folds=[])
        assert m.policy_ == "off" and m.fallback_ and not m.active_ and not m.replay_
        assert not m.gains_ and not m.approved_ and not m.paths_ and not m.anchor_
        assert m.smoother_ is None and m.permits_ == m.repeat_count_ == 0
        np.testing.assert_allclose(m.predict_proba(q)[:, 1], (count + 0.5) / 65)
    m.fit(np.ones_like(x), y, folds=cv)
    assert not m.fallback_ and not m.approved_
    assert np.ptp(m.decision_function(q)) < 1.0e-12
    for kw in ({"seed": -1}, {"policy": "always"}):
        with pytest.raises(ValueError):
            SignalPairBoost(**kw).fit(x, y)
    with pytest.raises(ValueError):
        m.fit(x, y, folds=cv[:2])
    with pytest.raises(ValueError):
        m.fit(x, np.arange(len(x)) % 3)
    with pytest.raises(ValueError, match="Both classes"):
        m.fit(x, np.isin(np.arange(len(y)), cv[0][1]), folds=cv)


@pytest.fixture
def study(monkeypatch):
    # The sibling research scripts alter sys.path and thread settings at import.
    modules = set(sys.modules)
    monkeypatch.syspath_prepend(str(HERE))
    for k in ("OPENBLAS", "MKL", "OMP", "NUMEXPR", "NUMBA"):
        monkeypatch.setenv(k + "_NUM_THREADS", "1")
    try:
        yield importlib.import_module("data66"), importlib.import_module("budget66")
    finally:
        for name in set(sys.modules) - modules:
            path = getattr(sys.modules[name], "__file__", None)
            if path and Path(path).resolve().is_relative_to(HERE.parent):
                sys.modules.pop(name, None)


def test_fake_clock_accounts_for_full_selection_and_external_labels(study, monkeypatch):
    # No wall-time assertions. Charge a distinct fee for each part of the estimator.
    _, budget = study
    assert budget.ceiling(64) == 10**9 and budget.ceiling(65) == 3 * 10**9
    assert budget.POLICIES == {
        "Signal": "auto",
        "Fresh": "fresh",
        "Always": "coverage",
        "Off": "off",
    }
    assert budget.profile("transfer")[2:] == (660201, 4)
    assert budget.profile("external")[2:] == (660202, 6)
    x, y, cv, q = sample()
    clock = 0

    def charge(fn, fee):
        def measured(*a, **kw):
            nonlocal clock
            clock += fee
            return fn(*a, **kw)

        return measured

    for obj, name, fee in [
        (sp, "gate_paths", 1),
        (sp.WeightedRanks, "fit", 2),
        (sp, "paths_local", 4),
        (sp, "evidence", 8),
        (sp, "calibration", 16),
        (sp, "paths_validated", 32),
        (sp, "columns", 64),
        (SignalPairBoost, "decision_function", 5),
    ]:
        monkeypatch.setattr(obj, name, charge(getattr(obj, name), fee))
    fake_time = SimpleNamespace(
        process_time_ns=lambda: clock, perf_counter_ns=lambda: clock
    )
    monkeypatch.setattr(budget, "time", fake_time)
    # Also charge the 3 inner predictions. The query belongs to inference only.
    fee = 4 + 4 * 2 + 3 * 4 + 3 * 8 + 16 + 32 + 3 * 64
    monkeypatch.setattr(budget, "ceiling", lambda p: fee)
    monkeypatch.setattr(budget, "METHODS", ("Signal",))
    monkeypatch.setattr(budget, "matrix_hash", lambda j: "synthetic")
    episodes = []
    for labels in (np.arange(len(q)) % 2, 1 - (np.arange(len(q)) % 2)):
        monkeypatch.setattr(
            budget.ss, "real", lambda _, labels=labels: ({}, x, y, q, labels, cv, 106)
        )
        steps = budget.job(None)
        assert len(steps) == 2 and steps[0]["step"] == 0 and steps[1]["step"] == 1
        row = steps[1]
        assert row["fit_ns"] == row["wall_ns"] == fee
        assert row["pred_ns"] == row["query_ns"] == 5 + 64
        assert row["active"] and row["approved"] == 1
        episodes.append(row)
    assert episodes[0]["digest"] == episodes[1]["digest"]
    assert episodes[0]["loss"] != episodes[1]["loss"]


def test_independent_pilot_transfer_and_inactive_refit(study, monkeypatch):
    data, _ = study
    mapping = {"auto": "g2", "final_fresh": "fresh", "final_always": "always"}
    with gzip.open(
        HERE / "refine_synthetic.csv.gz", "rt", encoding="utf-8", newline=""
    ) as stream:
        pilot = {
            (r["task"], int(r["repeat"]), int(r["B"]), r["policy"]): r
            for r in csv.DictReader(stream)
            if float(r["hi"]) == 1.125
            and int(r["mode"]) == 3
            and r["policy"] in mapping.values()
        }
    todo = {
        ("xor", 9000, 128),
        ("shift", 9000, 128),
        ("noise", 9000, 64),
        ("xor", 9003, 64),
    }
    for job in data.cases("synthetic"):
        key = job[1:4]
        if key not in todo:
            continue
        todo.remove(key)
        x, y, test, truth, folds, seed = data.unpack(job)
        coefs = []
        for policy, name in mapping.items():
            ref = pilot[(*key, name)]
            with monkeypatch.context() as mp:
                if int(ref["active"]) == 0:
                    forbidden = Mock(
                        side_effect=AssertionError("Inactive final pair was built")
                    )
                    mp.setattr(sp, "paths_validated", forbidden)
                    mp.setattr(sp, "paths", forbidden)
                    local = Mock(wraps=sp.paths_local)
                    mp.setattr(sp, "paths_local", local)
                m = SignalPairBoost(seed=seed, policy=policy).fit(x, y, folds=folds)
                if int(ref["active"]) == 0:
                    assert local.call_count == 3 and not m.paths_
                    if policy == "auto":
                        assert len(m.approved_) == 1
            z = m.decision_function(test)
            risk = (np.logaddexp(0.0, z) - truth * z).mean()
            assert risk == pytest.approx(float(ref["loss"]), abs=2.0e-8, rel=0)
            assert m.active_ == int(ref["active"])
            assert len(m.approved_) == int(ref["approve"])
            assert m.replay_ == int(ref["used"])
            assert m.repeat_count_ == int(ref["count"])
            np.testing.assert_allclose(
                m.coef_[2:4],
                [float(ref["main"]), float(ref["interaction"])],
                atol=2.0e-8,
                rtol=0,
            )
            coefs.append(m.coef_)
        np.testing.assert_array_equal(coefs[0], coefs[1])
        np.testing.assert_array_equal(coefs[0], coefs[2])
    assert not todo
