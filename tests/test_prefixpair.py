"""Independent prefix, calibration and paired CPU-checkpoint tests for 064b."""

import csv
import importlib
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from catboost import CatBoostClassifier, Pool
from scipy.optimize import minimize
from scipy.special import expit, log_expit
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from boostpaths import holdout_data, random_sources
from boostpaths.autopair import RankSmoother
from boostpaths.pairboost import gate_paths, paths
from boostpaths.prefixpair import PrefixPairBoost, agreement, pilots

HERE = Path(__file__).resolve().parents[1] / "research" / "auto064"


@pytest.fixture
def study_module(monkeypatch):
    # The study scripts use sibling imports and may prepend paths or set thread counts.
    names = (
        "prefix_budget",
        "analysis64",
        "catpath",
        "budget",
        "inputs64",
        "cat64",
        "gate64",
        "study063",
        "study",
        "novel",
    )
    old = {key: sys.modules.pop(key) for key in names if key in sys.modules}
    monkeypatch.syspath_prepend(str(HERE))
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        monkeypatch.setenv(key, "1")
    try:
        yield importlib.import_module
    finally:
        for key in names:
            sys.modules.pop(key, None)
        sys.modules.update(old)


def sample():
    rng = np.random.default_rng(38)
    x = rng.normal(size=(48, 5))
    y = (x[:, 0] + 0.5 * x[:, 1] * x[:, 2] + 1.5 * rng.normal(size=len(x)) > 0).astype(
        float
    )
    cv = list(StratifiedKFold(3, shuffle=True, random_state=10).split(x, y))
    return x, y, cv, rng.normal(size=(9, 5))


def test_agreement_is_scaled_correlation_with_clipping():
    y = np.arange(36) % 2
    z = np.arange(36, dtype=float)
    expected = np.sqrt(len(y)) * np.corrcoef(y, z)[0, 1]
    assert agreement(y, z) == pytest.approx((expected, expected / 4))
    assert agreement(y, z * 5 - 17) == pytest.approx((expected, expected / 4))
    assert agreement(y, np.ones_like(z)) == (0.0, 0.0)
    assert agreement(y, y) == pytest.approx((6.0, 1.0))
    assert agreement(y, -y) == pytest.approx((-6.0, 0.0))


def oracle_weights(x, y, cat):
    # Optimize the scalar objective independently, without using fitted derivatives.
    def objective(w):
        logits = x @ w[:-1] + w[-1]
        loss = -log_expit((2 * y - 1) * logits).sum()
        if cat:
            scale = w[:3].sum()
            drift = w[:3] - scale * np.array([0.25, 0.25, 0.5])
            return loss + 4 * ((scale - 1) ** 2 + drift @ drift + w[-1] ** 2)
        g, a, i, k, b = w
        return loss + 8 * (
            (g + a + k - 1) ** 2
            + (a - 0.2) ** 2
            + (i - 0.1) ** 2
            + (k - 0.2) ** 2
            + b * b
        )

    res = minimize(
        objective,
        np.zeros(x.shape[1] + 1),
        method="SLSQP",
        bounds=[(0, None)] * x.shape[1] + [(None, None)],
        options={"ftol": 1.0e-12, "maxiter": 500},
    )
    assert res.success, res.message
    return res.x


def plain_basis(x, y, q, seed):
    anchor = gate_paths(x, y, seed)
    assert len(anchor) == 3
    g = [
        np.mean([p.margins(q, (end,))[:, 0] for p in anchor], axis=0)
        for end in (64, 512)
    ]
    choices = []
    for policy in ("fresh", "coverage"):
        fits = paths(x, y, seed, policy, members=2)
        choices.append(np.mean([m.predict_parts(q) for m in fits], axis=0))
    k = RankSmoother.fit(x, y).margin(q)
    return np.column_stack([*g, *choices, k])


@pytest.mark.parametrize("policy", ["auto", "fresh", "coverage"])
def test_prefix_oof_mode_and_final_margins(policy):
    x, y, cv, q = sample()
    seed = 197
    m = clone(PrefixPairBoost(seed=seed, policy=policy)).fit(x, y, folds=cv)
    oof = np.empty((len(x), 7))
    for k, (a, v) in enumerate(cv):
        oof[v] = plain_basis(x[a], y[a], x[v], seed + 8192 * k)
    np.testing.assert_allclose(pilots(x, y, cv, seed), oof, rtol=0, atol=1.0e-12)
    fresh = log_expit((2 * y - 1) * oof[:, 2:4].sum(axis=1))
    coverage = log_expit((2 * y - 1) * oof[:, 4:6].sum(axis=1))
    diff = coverage - fresh
    gain = diff.mean()
    spread = diff.std(ddof=1) / np.sqrt(len(y))
    selected = (
        bool(gain > 0.5 * spread + 1.0e-10 / len(y))
        if policy == "auto"
        else policy == "coverage"
    )
    assert m.gain_ == pytest.approx(gain, abs=1.0e-12)
    assert m.spread_ == pytest.approx(spread, abs=1.0e-12)
    assert m.replay_ is selected and m.policy_ == ("coverage" if selected else "fresh")
    pos = 4 if selected else 2
    initial = (
        0.6 * oof[:, 1] + 0.2 * oof[:, pos] + 0.1 * oof[:, pos + 1] + 0.2 * oof[:, 6]
    )
    score = np.corrcoef(y, initial)[0, 1] * np.sqrt(len(y))
    rho = score / 4
    assert 0 < rho < 1
    assert m.agreement_ == pytest.approx(score, abs=1.0e-12)
    assert m.rho_ == pytest.approx(rho, abs=1.0e-12)

    def design(values):
        return np.column_stack(
            [
                (1 - rho) * values[:, 0] + rho * values[:, 1],
                values[:, pos : pos + 2],
                values[:, 6],
            ]
        )

    weights = oracle_weights(design(oof), y, False)
    final = design(plain_basis(x, y, q, seed + 24576))
    z = final @ weights[:4] + weights[-1]
    np.testing.assert_allclose(m.coef_, weights, rtol=0, atol=3.0e-6)
    np.testing.assert_allclose(m.predict_components(q), final, rtol=0, atol=1.0e-11)
    np.testing.assert_allclose(m.decision_function(q), z, rtol=0, atol=5.0e-6)
    np.testing.assert_allclose(m.predict_proba(q)[:, 1], expit(z), rtol=0, atol=2.0e-6)
    np.testing.assert_allclose(
        m.raw_margin(q), final @ [0.6, 0.2, 0.1, 0.2], rtol=0, atol=1.0e-11
    )


def test_oof_isolation_and_refitting_on_rare_labels():
    x, y, cv, q = sample()
    held = cv[0][1]
    changed = y.copy()
    changed[held] = 1 - y[held]
    a, b = (pilots(x, labels, cv, 879) for labels in (y, changed))
    np.testing.assert_array_equal(a[held], b[held])
    assert not np.array_equal(a, b)
    m = PrefixPairBoost()
    with pytest.raises(NotFittedError):
        m.predict_proba(q)
    m.fit(x, y, folds=cv)
    m.fit(x, np.arange(len(y)) < 2, folds=[])
    assert m.fallback_ and m.rho_ == m.agreement_ == 0 and m.policy_ == "off"
    assert not m.paths_ and not m.anchor_ and m.smoother_ is None
    np.testing.assert_allclose(m.predict_proba(q)[:, 1], 2.5 / 49)
    for params in ({"seed": -1}, {"policy": "off"}):
        with pytest.raises(ValueError):
            PrefixPairBoost(**params).fit(x, y)
    with pytest.raises(ValueError):
        m.fit(x, y, folds=cv[:2])


@pytest.mark.parametrize("task", ["cars", "bands", "colic", "maintenance"])
def test_cached_pilot_score_loss_and_policy(task):
    path = random_sources._CACHE / f"{random_sources._SOURCES[task].uci_id}.csv"
    if not path.is_file():
        pytest.skip(f"Optional public development cache absent: {path}")

    def archived(stem, model):
        with (HERE / f"{stem}.csv").open(encoding="utf-8", newline="") as stream:
            take = [
                r
                for r in csv.DictReader(stream)
                if r["task"] == task and r["model"] == model and r["repeat"] == "0"
            ]
        assert sorted(int(r["B"]) for r in take) == [64, 128]
        return {int(r["B"]): r for r in take}

    ref = archived("prefix_pilot", "blend_64_0.0_4")
    decision = archived("pilot", "weight_8_0.2_8.0")
    x, y = random_sources.load_task(task)
    index = (holdout_data.TASKS + random_sources.TASKS).index(task)
    seed = 1550000000 + 32768 * (4 * index)
    order = np.random.default_rng([954171, index, 0]).permutation(len(y))
    for n in (64, 128):
        train, test = order[:n], order[128:]
        inner = seed if n == 64 else 954171000 + 4 * index
        folds = StratifiedKFold(3, shuffle=True, random_state=inner).split(
            x[train], y[train]
        )
        m = PrefixPairBoost(seed=seed).fit(x[train], y[train], folds=folds)
        assert int(m.replay_) == int(decision[n]["replay"])
        assert m.agreement_ == pytest.approx(float(ref[n]["score"]), abs=2.0e-10, rel=0)
        assert m.rho_ == pytest.approx(
            np.clip(float(ref[n]["score"]) / 4, 0, 1), abs=1.0e-10, rel=0
        )
        assert log_loss(y[test], m.predict_proba(x[test])) == pytest.approx(
            float(ref[n]["loss"]), abs=2.0e-7, rel=0
        )


class OneThreadCat(CatBoostClassifier):
    def get_feature_importance(self, *args, **kwargs):
        return super().get_feature_importance(*args, **{**kwargs, "thread_count": 1})


def cat_columns(x, y, q, seed):
    c = OneThreadCat(
        iterations=192,
        depth=3,
        learning_rate=0.07,
        border_count=32,
        random_seed=seed,
        task_type="CPU",
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )
    c.fit(Pool(x, y, thread_count=1))
    stages = list(
        c.staged_predict(
            Pool(q, thread_count=1),
            prediction_type="RawFormulaVal",
            eval_period=48,
            thread_count=1,
        )
    )
    assert len(stages) == 4
    return np.column_stack([stages[i] for i in (0, 1, 3)])


def test_catpath_staged_predictions_and_calibration(study_module):
    catpath = study_module("catpath")
    x, y, cv, q = sample()
    seed = 457
    with threadpool_limits(limits=1):
        m = catpath.fit(x, y, cv, seed)
        assert m.fitted.tree_count_ == 192
        oof = np.empty((len(y), 3))
        for k, (a, v) in enumerate(cv):
            oof[v] = cat_columns(x[a], y[a], x[v], seed + 8192 * k)
        w = oracle_weights(oof, y, True)
        manual = cat_columns(x, y, q, seed + 24576) @ w[:3] + w[3]
    np.testing.assert_allclose(m.weights, w, atol=4.0e-6, rtol=0)
    np.testing.assert_allclose(m.decision_function(q), manual, atol=1.0e-5, rtol=0)
    with pytest.raises(ValueError):
        m.decision_function(q[:, :-1])


def test_paired_cpu_checkpoint_and_timeout_with_fake_clock(study_module, monkeypatch):
    pd = pytest.importorskip("pandas")
    budget = study_module("prefix_budget")
    analysis = study_module("analysis64")
    tick = 15_625_000
    ticks = {
        "PrefixPair": [14, 18, 16, 16],
        "CatPath": [26, 16, 24],
        "Gate": [33, 40],
        "GateFull": [67],
        "CatFull": [20, 44],
    }
    seed = 984
    # The first member is deliberately better than some later ensemble prefixes.
    x = np.arange(74, dtype=float).reshape(-1, 1)
    y = (x[:, 0] % 2).astype(int)
    train, test = np.arange(64), np.arange(64, 74)
    folds = list(
        StratifiedKFold(3, shuffle=True, random_state=10).split(x[train], y[train])
    )
    clock = SimpleNamespace(ns=0)
    clock.process_time_ns = lambda: clock.ns
    clock.perf_counter_ns = lambda: 2 * clock.ns
    count = Counter()
    scale = [3.0, -4.0, 2.0, -3.0]

    def fake_fit(name, xx, yy, cv, s):
        np.testing.assert_array_equal(xx, x[train])
        np.testing.assert_array_equal(yy, y[train])
        assert cv is folds
        k = count[name]
        count[name] += 1
        expected = (
            seed
            if k == 0
            else int(np.random.default_rng([seed, 641901, k]).integers(1 << 30))
        )
        assert s == expected
        clock.ns += ticks[name][k] * tick

        def predict(q):
            clock.ns += tick
            return scale[k] * (2 * (q[:, 0] % 2) - 1)

        return SimpleNamespace(decision_function=predict)

    def simulate(target):
        count.clear()
        labels = y.copy()
        labels[test] = target
        job = ("dev", "toy", 0, 64, x, labels, train, test, folds, seed)
        frame = pd.DataFrame(budget.job(job))
        assert dict(count) == {key: len(t) for key, t in ticks.items()}
        return frame

    monkeypatch.setattr(budget, "time", clock)
    monkeypatch.setattr(budget, "fit", fake_fit)
    z = simulate(y[test])
    other = simulate(1 - y[test])
    pd.testing.assert_frame_equal(
        z.drop(columns=["loss", "auc", "brier"]),
        other.drop(columns=["loss", "auc", "brier"]),
    )
    assert not np.array_equal(z.loss, other.loss)
    for name, v in ticks.items():
        rows = z[z.model == name]
        np.testing.assert_array_equal(rows.fit_ns, np.cumsum([0, *v]) * tick)
        np.testing.assert_array_equal(rows.wall_ns, 2 * rows.fit_ns)
        np.testing.assert_array_equal(rows.pred_ns, np.arange(len(rows)) * tick)
        for row in rows.itertuples():
            gain = np.mean(scale[: row.step]) if row.step else 0.0
            margin = (2 * y[test] - 1) * gain if row.step else np.zeros(len(test))
            assert row.digest == sha256(margin.astype("<f8").tobytes()).hexdigest()
            assert row.loss == pytest.approx(-log_expit(gain))

    chosen = analysis.stop(z, "cpu1000")
    selected = chosen.set_index("model")
    assert selected.step.to_dict() == {
        "PrefixPair": 4,
        "CatPath": 2,
        "Gate": 1,
        "GateFull": 0,
        "CatFull": 2,
    }
    assert selected.loc["GateFull", "timeout"] and selected.timeout.sum() == 1
    assert selected.loc["PrefixPair", "fit_ns"] == 1_000_000_000
    assert analysis.stop(z, "cpu500").set_index("model").at["PrefixPair", "step"] == 2
    assert (
        analysis.stop(z, "query1000").set_index("model").at["PrefixPair", "step"] == 3
    )
    contrasts = {
        (scope, ref): rows
        for _, scope, ref, rows in analysis.pair_table(
            z, {"cpu1000": chosen}, target="PrefixPair", rivals=["CatPath", "GateFull"]
        )
    }
    capped = contrasts["strict", "CatPath"].iloc[0]
    assert capped.step_x == 2 and capped.step_y == 2
    assert capped.fit_ns_x == 32 * tick and capped.fit_ns_y == 42 * tick
    assert contrasts["normal", "GateFull"].iloc[0].timeout_y
    assert (
        contrasts["complete", "GateFull"].empty
        and contrasts["strict", "GateFull"].empty
    )
    rare = y.copy()
    rare[train] = 0
    rare[train[:2]] = 1
    count.clear()
    rows = budget.job(("dev", "rare", 0, 64, x, rare, train, test, [], seed))
    assert not count
    start = analysis.stop(pd.DataFrame(rows), "cpu1000")
    assert start.fallback.eq(1).all() and not start.timeout.any()
    np.testing.assert_allclose(
        start.loss, log_loss(y[test], np.full(len(test), 2.5 / 65))
    )
