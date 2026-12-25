"""Protocol 020. First-nine chronology, simulator, selections and paired comparisons."""
from collections import Counter
import csv
from dataclasses import fields
from itertools import product
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from boostpaths import first_nine as nine
from boostpaths import rollout as rt
from boostpaths.cli import sha

ROOT = Path("results/020")
CFG, BASIS = nine.snapshot()
ALGORITHMS = ("catboost", "xgboost", "lightgbm")
LAWS = ("credit", "threshold")
WORLDS = ("repeat", "fade")
METHODS = ("context", "ordered", "permuted", "challenger", "forest",
           "ratio", "score", "step", "amount")
KEYS = list(product(ALGORITHMS, range(96), LAWS))


def risk(query, law, sign):
    a, b, _, d, e, f = query.x[:, :6].T
    if law == "credit":
        z = (-2.4 + (1.6 + 4*np.maximum(.1-d, 0))*a + .95*b
             - 3.5*(d-.1) - .65*(e-1.6) - .7*(f-.4))
    else:
        z = np.full(len(a), -2.8)
        z[b > .55] += 1.2
        z[(a > .18) & (d < .1)] += 1.1
        z[(e < 1.3) & (f < .45)] += .9
        z[d < 0] += .7
    amount = query.amount
    dose = np.where(amount <= 25, np.maximum(0., amount-12.5)/12.5,
                    1 + sign*(amount-25)/25)
    odds = np.exp(z)*np.exp2(dose)
    return odds/(1+odds)


def test_threshold_boundaries_and_continuous_amount_effect():
    x = np.tile([.18, .55, .37, .1, 1.3, .45, .2, .2, .2, .2], (9, 1))
    x[1, 1] = .551
    x[2:4, 0] = .181
    x[3:5, 3] = 0.
    x[5, 3] = -.001
    x[6:8, 4] = 1.29
    x[7:, 5] = .449
    changes = [0, 1.2, 0, 1.1, 0, .7, 0, .9, 0]
    for amount, rise, fade in [(12.5, 0, 0), (18.75, .5, .5), (25, 1, 1),
                               (37.5, 1.5, .5), (50, 2, 0)]:
        group = rt.Requests(x, np.full(9, amount), amount/x[:, 0])
        for sign, dose in [(1, rise), (-1, fade)]:
            p = nine.risk(group, "threshold", [1, sign])
            np.testing.assert_allclose(p, expit(-2.8+np.array(changes)+np.log(2)*dose))
            for law in LAWS:
                np.testing.assert_allclose(nine.risk(group, law, [1, sign]), risk(group, law, sign))
    with pytest.raises(ValueError):
        nine.risk(group, "other", [1, 1])


@pytest.mark.parametrize("law", LAWS)
def test_rolling_window_and_only_historical_outcomes(law):
    assert {f.name for f in fields(rt.Requests)} == {"x", "amount", "revenue"}
    rep = 7
    before, source, y, recent, first = nine.history(CFG, rep, law)
    data = [rt.requests(CFG, rep, s) for s in range(4)]
    full = np.vstack([r.x for r in data])
    assert len(np.unique(full[:, -1])) == len(full) == 3618
    labels = []
    for i, block in enumerate(data[:3]):
        u = np.random.default_rng([CFG["seed"], rep, i, 33]).random(len(block.x))
        labels.extend(u < risk(block, law, 0))
    np.testing.assert_array_equal(before.x, full[:3009])
    np.testing.assert_array_equal(before.y, labels[:3009])
    np.testing.assert_array_equal(source.x, full[3009:3609])
    np.testing.assert_array_equal(y, labels[3009:])
    np.testing.assert_array_equal(recent.x, full[609:3609])
    np.testing.assert_array_equal(recent.y, labels[609:])
    np.testing.assert_array_equal(first.x, full[3609:])
    assert np.all((first.amount > 25) & (first.amount <= 50))


def test_forecast_precedes_current_risk_and_uses_the_matured_sample(monkeypatch):
    cfg = {**CFG, "iterations": 8, "regressor": {**CFG["regressor"], "n_estimators": 8}}
    rep, law = 2, "threshold"
    events = []
    evaluate, fit, forecast = nine.risk, rt.fit_booster, nine.forecast

    def observed_risk(group, name, signs):
        events.append(("risk", len(group.x), tuple(signs)))
        return evaluate(group, name, signs)

    def booster(settings, alg, base, seed):
        events.append(("fit", len(base.x)))
        return fit(settings, alg, base, seed)

    def before_evaluation(settings, alg, rng, before, source, y, recent, first):
        result = forecast(settings, alg, rng, before, source, y, recent, first)
        _, logistic, trees, _, chosen = result
        train = np.column_stack((source.x, source.amount/12.5))
        test = np.column_stack((first.x, first.amount/25))
        scaler = StandardScaler().fit(train)
        lr = LogisticRegression(**cfg["logistic"]).fit(scaler.transform(train), y)
        forest = ExtraTreesRegressor(**cfg["regressor"], random_state=rng.learner, n_jobs=1)
        np.testing.assert_allclose(lr.predict_proba(scaler.transform(test))[:, 1], logistic)
        np.testing.assert_allclose(forest.fit(train, y).predict(test), trees)
        assert set(chosen) == set(METHODS)
        events.append(("selected", len(chosen)))
        return result

    def forbidden(*args, **kwargs):
        pytest.fail("No separate test labels may be generated")

    monkeypatch.setattr(rt, "outcomes", forbidden)
    monkeypatch.setattr(nine, "risk", observed_risk)
    monkeypatch.setattr(rt, "fit_booster", booster)
    monkeypatch.setattr(nine, "forecast", before_evaluation)
    nine.task((cfg, "catboost", rep, law))
    assert events == [
        ("risk", 3000, (1, 0)), ("risk", 9, (1, 0)), ("risk", 600, (1, 0)),
        ("fit", 3009), ("fit", 3000), ("selected", 9),
        ("risk", 9, (1, 1)), ("risk", 9, (1, -1))]


def test_exact_ties_choose_earliest_request(monkeypatch):
    cfg = {**CFG, "iterations": 5, "regressor": {**CFG["regressor"], "n_estimators": 5}}
    *past, first = nine.history(cfg, 1, "threshold")
    duplicate = rt.Requests(*(np.repeat(v[:1], 9, axis=0)
                              for v in (first.x, first.amount, first.revenue)))
    monkeypatch.setattr(nine, "history", lambda *args: (*past, duplicate))
    records, chosen, hits, regret = nine.task((cfg, "catboost", 1, "threshold"))
    for name in METHODS:
        assert len({r[name] for r in records}) == 1
        assert chosen[name] == 0
        assert all(r["best"] == 0 and r[name] == 1 for r in hits)
        assert all(r[name] == 0 for r in regret)
    assert not chosen["switched"]


def read(name):
    with (ROOT / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def tag(row):
    return row["algorithm"], int(row["replicate"]), row["law"]


def maximum(values):
    return min(range(len(values)), key=lambda i: (-values[i], i))


def test_all_5184_scores_picks_regrets_and_switches():
    scores, choices, metrics, regret = map(read, ("scores", "choices", "metrics", "regret"))
    assert len(scores) == 5184 and len(choices) == 576
    assert len(metrics) == len(regret) == 1152
    inputs = [rt.requests(CFG, i, 3) for i in range(96)]
    auxiliary = {}
    for j, (key, chosen) in enumerate(zip(KEYS, choices, strict=True)):
        _, rep, law = key
        query = inputs[rep]
        records = scores[9*j:9*j+9]
        assert tag(chosen) == key and all(tag(r) == key for r in records)
        assert [int(r["row"]) for r in records] == list(range(9))
        x = {name: np.array([float(r[name]) for r in records])
             for name in records[0] if name not in ("algorithm", "law", "replicate", "row")}
        assert np.isfinite(np.stack(list(x.values()))).all()
        for name in ("trees", "logistic", "q", *METHODS[:3]):
            assert np.all((x[name] >= 0) & (x[name] <= 1))
        # Neither challenger depends on the choice of the current production engine.
        for name in ("trees", "logistic"):
            same = auxiliary.setdefault((rep, law, name), x[name])
            assert np.array_equal(x[name], same)
        a, revenue = query.amount, query.revenue
        direct = dict(amount=a, revenue=revenue, ratio=a/revenue, step=(a-25)/revenue,
                      score=x["q"], forest=abs(x["trees"]-x["q"]),
                      challenger=abs(x["logistic"]-x["q"]))
        for name, value in direct.items():
            assert np.array_equal(x[name], value)
        picks = {m: maximum(x[m]) for m in METHODS}
        assert all(int(chosen[m]) == picks[m] for m in METHODS)
        best = []
        for t, (world, sign) in enumerate(zip(WORLDS, (1, -1), strict=True)):
            hits, gaps = metrics[2*j+t], regret[2*j+t]
            assert tag(hits) == tag(gaps) == key and hits["world"] == gaps["world"] == world
            assert hits["k"] == "1"
            p = risk(query, law, sign)
            np.testing.assert_allclose(x["p_"+world], p, rtol=0, atol=2e-15)
            error = abs(x["q"]-p)
            best.append(maximum(error))
            assert int(hits["best"]) == best[-1]
            for m, i in picks.items():
                assert int(hits[m]) == int(i == best[-1])
                assert abs(float(gaps[m])-(max(error)-error[i])) < 3e-15
        assert int(chosen["switched"]) == int(best[0] != best[1])


def test_frozen_plan_summaries_and_all_paired_intervals():
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    lock = ROOT / "protocol.lock.json"
    frozen = json.loads(lock.read_text(encoding="utf-8"))
    assert all(frozen[k] == v for k, v in BASIS.items())
    assert manifest["protocol_sha256"] == BASIS["protocol_sha256"]
    assert manifest["protocol_lock_sha256"] == sha(lock)
    assert all(sha(ROOT / name) == digest for name, digest in manifest["files"].items())
    assert manifest["primary"] == manifest["outcome"]["threshold_repeat"]["contrasts"]["challenger_ratio"]
    metrics, choices, regret = map(read, ("metrics", "choices", "regret"))
    rng = np.random.default_rng([CFG["seed"], 999])
    sample = rng.choice(96, size=(10000, 96))
    for law, world in product(LAWS, WORLDS):
        summary = manifest["outcome"][law+"_"+world]
        rows = [r for r in metrics if r["law"] == law and r["world"] == world]
        gaps = [r for r in regret if r["law"] == law and r["world"] == world]
        switched = sum(int(r["switched"]) for r in choices if r["law"] == law)
        assert summary["switched"] == switched/288
        for m in METHODS:
            assert summary["recall"][m] == pytest.approx(sum(int(r[m]) for r in rows)/288)
            assert summary["regret"][m] == pytest.approx(sum(float(r[m]) for r in gaps)/288)
            for a in ALGORITHMS:
                rate = sum(int(r[m]) for r in rows if r["algorithm"] == a)/96
                assert rate == pytest.approx(summary["by_algorithm"][a][m])
        assert len(summary["contrasts"]) == 6
        for label, saved in summary["contrasts"].items():
            left, right = label.split("_")
            counts = np.zeros(96, dtype=int)
            for r in rows:
                counts[int(r["replicate"])] += int(r[left])-int(r[right])
            signs = Counter(np.sign(counts))
            assert signs[1] == saved["positive"] and signs[-1] == saved["negative"]
            assert signs[0] == 96-saved["positive"]-saved["negative"]
            assert saved["mean"] == pytest.approx(counts.sum()/288, abs=1e-14)
            bounds = np.percentile(counts[sample].sum(axis=1)/288, [2.5, 97.5])
            np.testing.assert_allclose(bounds, [saved["low"], saved["high"]], atol=1e-14, rtol=0)
