"""Protocol 018. Information available at each stage of the simulated rollout."""
from dataclasses import astuple, fields, replace
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

from boostpaths import engines
from boostpaths import rollout as rt


CFG = json.loads(Path("experiments/018.json").read_text(encoding="utf-8"))


def test_separate_companies_amounts_and_random_streams():
    assert {f.name for f in fields(rt.Requests)} == {"x", "amount", "revenue"}
    assert {f.name for f in fields(rt.Labeled)} == {"x", "y"}
    ids, seeds, uniforms = [], [], []
    for rep in range(48):
        seeds.extend(astuple(rt.seeds(CFG, rep)))
        for stage, (size, low, high) in enumerate([
            (3000, 1, 12.5), (9, 12.5, 25), (600, 12.5, 25), (9, 25, 50), (400, 25, 50),
        ]):
            r = rt.requests(CFG, rep, stage)
            assert r.x.shape == (size, 10)
            assert np.all((r.amount > low) & (r.amount <= high))
            assert np.all((r.revenue >= 40) & (r.revenue <= 400))
            np.testing.assert_allclose(r.x[:, 0], r.amount/r.revenue)
            np.testing.assert_allclose(r.x[:, 1], r.x[:, 0]+r.x[:, 2])
            ids.append(r.x[:, -1])  # A continuous noise feature identifies the company.
            u = np.random.default_rng([CFG["seed"], rep, stage, 33]).random(size)
            uniforms.append(u)
            previous = None
            for signs in [(0, 0), (0, 1), (1, -1), (1, 1)]:
                y = rt.outcomes(CFG, rep, stage, r, signs)
                np.testing.assert_array_equal(y, u < rt.probability(r, signs))
                if previous is not None and signs != (1, -1):
                    assert np.all(y >= previous)
                previous = y
    for values in (np.concatenate(ids), np.concatenate(uniforms), seeds):
        assert len(values) == len(np.unique(values))


def test_inclusion_and_timing_of_revealed_rows():
    rep = 3
    for first in (0, 1):
        history = rt.archive(CFG, rep, first)
        blocks = [rt.requests(CFG, rep, i) for i in range(5)]
        labels = [rt.outcomes(CFG, rep, i, r, (first, 0)) for i, r in enumerate(blocks[:3])]
        x = np.vstack([r.x for r in blocks[:3]])
        y = np.concatenate(labels)
        np.testing.assert_array_equal(history.initial.x, x[:3009])
        np.testing.assert_array_equal(history.initial.y, y[:3009])
        np.testing.assert_array_equal(history.source.x, x[3009:])
        np.testing.assert_array_equal(history.source_y, y[3009:])
        np.testing.assert_array_equal(history.recent.x, x[609:])
        np.testing.assert_array_equal(history.recent.y, y[609:])
        np.testing.assert_array_equal(history.early.x, blocks[3].x)
        np.testing.assert_array_equal(history.future.x, blocks[4].x)
        assert not np.intersect1d(history.initial.x[:, -1], history.source.x[:, -1]).size
        assert not np.intersect1d(history.recent.x[:, -1], history.early.x[:, -1]).size


def test_continuous_odds_multiplier_at_boundaries():
    a = np.array([3., 12.5, 18.75, 25., 37.5, 50.])
    x = rt.requests(CFG, 2, 4).x[:len(a)].copy()
    x[:, 0] = a/100
    x[:, 1] = x[:, 0]+x[:, 2]
    query = rt.Requests(x, a, np.full(len(a), 100.))
    base = rt.probability(query, [0, 0])
    for key, increments in {
        "null": [0]*6, "repeat": [0, 0, .5, 1, 1.5, 2],
        "fade": [0, 0, .5, 1, .5, 0], "new": [0, 0, 0, 0, .5, 1],
    }.items():
        p = rt.probability(query, CFG["worlds"][key])
        np.testing.assert_allclose((p/(1-p))/(base/(1-base)), np.exp2(increments))


@pytest.mark.parametrize("algorithm", CFG["algorithms"])
def test_features_use_only_the_scorer_and_request(algorithm, monkeypatch):
    pytest.importorskip(algorithm)
    cfg = {**CFG, "iterations": 12, "matured": 32, "queries": 25}
    d, rng = rt.archive(cfg, 4, 1), rt.seeds(cfg, 4)
    early_y = rt.outcomes(cfg, 4, 3, d.early, [1, 1])
    fit = rt.fit_booster
    calls = []

    def spy(c, name, history, seed):
        model = fit(c, name, history, seed)
        calls.append((history, model, seed))
        return model

    def forbidden(*args, **kwargs):
        pytest.fail("Scoring must not access the simulator's probabilities or outcomes")

    monkeypatch.setattr(rt, "fit_booster", spy)
    monkeypatch.setattr(rt, "probability", forbidden)
    monkeypatch.setattr(rt, "outcomes", forbidden)
    src = rt.historical_features(cfg, algorithm, d, rng)
    # Swap all source outcomes after the source model is frozen.
    other = rt.historical_features(cfg, algorithm, replace(d, source_y=1-d.source_y), rng)
    for name in src.fields:
        np.testing.assert_array_equal(src.fields[name], other.fields[name])
    zero, first = rt.current_features(cfg, algorithm, d, rng)
    nine, excluded = rt.current_features(cfg, algorithm, d, rng, early_y)
    assert first is not None and excluded is None
    assert [s for _, _, s in calls] == [rng.initial]*2 + [rng.current]*2
    assert calls[0][0] is d.initial and calls[2][0] is d.recent
    np.testing.assert_array_equal(calls[3][0].x, np.vstack([d.recent.x, d.early.x]))
    np.testing.assert_array_equal(calls[3][0].y, np.r_[d.recent.y, early_y])
    for j, r, cap, f in [(0, d.source, 12.5, src), (2, d.early, 25, first),
                          (2, d.future, 25, zero), (3, d.future, 25, nine)]:
        booster = calls[j][1]
        q = expit(engines.margin(algorithm, booster, r.x))
        anchor = r.x.copy()
        anchor[:, 0] = cap/r.revenue
        anchor[:, 1] = anchor[:, 2]+anchor[:, 0]
        q0 = expit(engines.margin(algorithm, booster, anchor))
        np.testing.assert_allclose(f.q, q)
        np.testing.assert_allclose(f.fields["model"][:, :10], r.x)
        np.testing.assert_allclose(f.fields["model"][:, -1], q)
        np.testing.assert_allclose(f.fields["raw"][:, 0], r.amount)
        np.testing.assert_allclose(f.fields["scaled"][:, 0], r.amount/cap)
        np.testing.assert_allclose(f.fields["context"], np.column_stack([
            r.revenue/cap, cap/r.revenue, (r.amount-cap)/r.revenue, q0, q-q0]))
        v = engines.prediction_path(algorithm, booster, r.x).increments
        np.testing.assert_allclose(f.fields["bag"][:, 0], abs(v).sum(axis=1))
        np.testing.assert_allclose(f.fields["ordered"][:, 3], v[:, -3:].sum(axis=1))
        seed = rng.initial_permutation if j == 0 else rng.current_permutation
        tail = np.random.default_rng(seed).permutation(v.shape[1])[-3:]
        np.testing.assert_allclose(f.fields["permuted"][:, 3], v[:, tail].sum(axis=1))


def test_learners_receive_only_revealed_residuals(monkeypatch):
    cfg = {**CFG, "iterations": 6, "matured": 36}
    d, rng = rt.archive(cfg, 5, 1), rt.seeds(cfg, 5)
    src = rt.historical_features(cfg, "catboost", d, rng)
    observed = d.source_y[:27]
    recorded = []

    class Recorder:
        def __init__(self, **options):
            assert options == dict(**cfg["regressor"], n_jobs=1, random_state=rng.learner)

        def fit(self, x, y):
            recorded.append((x, y))
            return self

        def predict(self, x):
            return np.linspace(-.9, .8, len(x))

    def forbidden(*args, **kwargs):
        pytest.fail("The diagnostic learner must not access simulator probabilities")

    monkeypatch.setattr(rt, "ExtraTreesRegressor", Recorder)
    monkeypatch.setattr(rt, "probability", forbidden)
    fitted = rt.fit_diagnostics(cfg["regressor"], rng.learner, src, observed)
    for name, (x, y) in zip(fitted, recorded, strict=True):
        expected = observed-src.q[:len(observed)]
        np.testing.assert_array_equal(y, abs(expected) if name == "naive" else expected)
        np.testing.assert_array_equal(x, rt.matrix(src, name)[:len(y)])
    np.testing.assert_array_equal(rt.matrix(src, "context"), rt.matrix(src, "naive"))
    assert rt.matrix(src, "ordered").shape == rt.matrix(src, "permuted").shape
    scores, signed = rt.predict(fitted, src)
    for name in fitted:
        np.testing.assert_array_equal(scores[name], abs(signed[name]))
    for invalid in [[], [0, 1, .12], [0]*37, [[0], [1]], [np.nan]]:
        with pytest.raises(ValueError):
            rt.fit_diagnostics(cfg["regressor"], rng.learner, src, invalid)


def test_ties_small_groups_and_nonfinite_predictions():
    truth = np.array([.5, .5, .1, .1, .2, .5, .1, .1, .1, 1.])
    order = rt.ranking(truth, {"x": np.ones(10)}, ("x",))
    np.testing.assert_array_equal(order[0], [9, 0, 1, 5, 4, 2, 3, 6, 7, 8])
    np.testing.assert_array_equal(order[1], np.arange(10))
    assert rt.batches(order, ("x",)) == {"k": 1, "x": 1}
    with pytest.raises(ValueError):
        rt.hits(order, truth > .1, ("x",))
    with pytest.raises(ValueError):
        rt.ranking(truth, {"x": np.full(10, np.nan)}, ("x",))
