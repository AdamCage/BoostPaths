"""Synthetic arithmetic checks only. No simulated history from 056 is evaluated."""
import csv
import io

import numpy as np
import pytest
from scipy.special import logit

pytest.importorskip("numba")

from boostpaths import rare_risk as rare


def test_probabilities_and_threshold():
    inside = np.array([rare.THRESHOLD, np.nextafter(rare.THRESHOLD, np.inf)]) > rare.THRESHOLD
    probs = []
    for rate in rare.RATES:
        p = rare.probability(inside, rate)
        assert p[0] < p[1]
        assert .9*p[0]+.1*p[1] == pytest.approx(rate)
        probs.append(p)
    assert (np.diff(probs, axis=0) > 0).all()
    assert [rare.stratum(i) for i in [0, 1, 4, 5, 512]] == ["0", "1-4", "1-4", "5+", "5+"]


def test_conditional_cross_entropy_and_subgroup_bias():
    inside = np.array([True, False, False, True, False])
    p = rare.probability(inside, .05)
    pred = np.column_stack((p, [.2, .4, .4, .8, .4], [.3]*5))
    expected = -p[:, None]*np.log(pred) - (1.-p[:, None])*np.log1p(-pred)
    out = rare.measures(logit(pred), inside, .05)
    for suffix, mask in (("", slice(None)), ("_in", inside), ("_out", ~inside)):
        delta = pred[mask].mean(axis=0) - p[mask].mean()
        np.testing.assert_allclose(out["loss"+suffix], expected[mask].mean(axis=0), atol=1e-14)
        np.testing.assert_allclose(out["bias"+suffix], delta, atol=1e-14)
        np.testing.assert_allclose(out["abs_bias"+suffix], np.abs(delta), atol=1e-14)
    np.testing.assert_allclose(out["q90_in"], [.41, .74, .3])
    np.testing.assert_array_equal(out["constant"], [0, 0, 1])
    with pytest.raises(ValueError):
        rare.measures(logit(pred), np.ones(len(p), dtype=bool), .05)


def _zero_events(monkeypatch):
    # Deliberately artificial X, no RNG, zero positive labels at all three rates.
    x = np.zeros((512, 10))
    x[::5, 0] = 2.
    u = np.full(512, .999)
    monkeypatch.setattr(rare, "TEST", 10)
    monkeypatch.setattr(rare, "draw", lambda r: (x, x[:10], u))
    return rare.history(0)


def test_zero_event_draw_keeps_every_model_and_matches_jeffreys(monkeypatch):
    rows = _zero_events(monkeypatch)
    assert len(rows) == 2*3*8*4
    for row in rows:
        assert row["events"] == row["events_in"] == row["x0_used"] == row["trees"] == 0
        assert row["stratum"] == "0" and row["constant"] == 1
        assert row["q90_in"] == pytest.approx(.5 / (row["n"]+1))
    means, pairs = rare.summarize(rows, reps=1)
    assert len(means) == 2*3*4*4*8 and len(pairs) == 2*3*4*4*4
    for pair in pairs:
        assert pair["loss_se"] is None
        if pair["stratum"] in ("0", "all"):
            assert pair["histories"] == 1 and pair["loss"] == 0.
        else:
            assert pair["histories"] == 0 and pair["loss"] is None
    reread = list(csv.DictReader(io.StringIO(rare._csv(rows).decode())))
    other_means, other_pairs = rare.summarize(reread, reps=1)
    assert rare._csv(other_means) == rare._csv(means)
    assert rare._csv(other_pairs) == rare._csv(pairs)


def test_paired_standard_errors_and_no_silent_exclusion(monkeypatch):
    source = _zero_events(monkeypatch)
    rows = []
    for rep, events in enumerate((0, 1, 4, 5)):
        for r in source:
            delta = rep*.001 if r["method"] in ("shared", "delete") else 0.
            rows.append(dict(r, rep=rep, events=events, stratum=rare.stratum(events),
                             model_seed=56801000+rep, data_seed=56800000+rep,
                             loss=1.+rep+delta))
    means, pairs = rare.summarize(rows, reps=4)
    for pair in pairs:
        group = pair["stratum"]
        assert pair["histories"] == {"all": 4, "0": 1, "1-4": 2, "5+": 1}[group]
        if group == "all":
            assert pair["loss"] == pytest.approx(.0015)
            assert pair["loss_se"] == pytest.approx(.001*np.sqrt(5/3)/2)
        elif group == "1-4":
            assert pair["loss_se"] == pytest.approx(.0005)
        else:
            assert pair["loss_se"] is None
    assert sum(r["histories"] for r in means if r["stratum"] != "all") == len(rows)
    for corrupted in (rows[:-1], [*rows, rows[0]], [dict(rows[0], loss=np.nan), *rows[1:]],
                      [dict(rows[0], events=2, stratum="1-4"), *rows[1:]]):
        with pytest.raises(ValueError):
            rare.summarize(corrupted, reps=4)
