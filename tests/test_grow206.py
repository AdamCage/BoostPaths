"""Direct enumeration checks for the one-sign growth study. No production model fit."""
from copy import deepcopy
from itertools import product
import json

import numpy as np
import pytest

from research.grow206 import run as r


def _direct(x, cuts):
    out = np.ones(x.shape[1])
    for j, k in cuts:
        out *= np.where(x[j] < k, -1., 1.)
    return out


def _gain(y, s):
    return float((np.mean((y-y.mean())*s))**2/(.25*np.mean((s-s.mean())**2)+.01))


def _grid(d):
    x = np.array(list(product(range(8), repeat=d)), dtype=np.int8).T
    return np.vstack((x, np.zeros((8-d, x.shape[1]), dtype=np.int8)))


def test_laws_are_fresh_paired_and_no_supplied_support():
    assert r.SEED != r.sweep.SEED and r.REPS >= 64 and r.SIZES == (512, 2048, 8192)
    assert r.FOUR == tuple(map(tuple, r.sweep.SUPPORTS)) and len(r.SUBSETS) == 162
    for case in r.CASES:
        x, y, truth, strength = r.sample(case, 512, 0)
        assert x.shape == (8, 512) and set(y) == {0., 1.}
        assert not np.array_equal(x, r.sample(case, 512, 1)[0])
        if case in ("main", "weak", "null"):
            assert len(truth) == int(case != "null")
            continue
        assert strength == .3
        target = [k for j, k in truth]
        a, b, cols = r.sweep.sample(512, target, np.random.default_rng([*r.key(case, 512, 0), 0]))
        np.testing.assert_array_equal(x, a)
        np.testing.assert_array_equal(y, b)
        np.testing.assert_array_equal(cols, [j for j, k in truth])


def test_all_screening_values_and_single_seed_match_direct_products():
    x, y, _, _ = r.sample("mixed", 512, 9)
    starts = r.starts(x, y, [9])
    scores = {}
    for anchor in (2, 4, 6):
        candidates = r.SUBSETS if anchor == 4 else r.FOUR
        scores[anchor] = [_gain(y, _direct(x, [(j, anchor) for j in cols])) for cols in candidates]
        np.testing.assert_allclose(r._scores(x, y, anchor), scores[anchor], atol=1e-14)
    np.testing.assert_array_equal(r._scores(x, y, 4)[-70:], r.sweep.screening_scores(x, y))
    for k, expected in (("median4", max(scores[4][-70:])), ("anchors4", max(max(v[-70:]) for v in scores.values())),
                         ("grow1", max(scores[4][:8])), ("growall", max(scores[4]))):
        assert _gain(y, _direct(x, starts[k])) == pytest.approx(expected)
    assert starts["growall"] == starts["seedall"]


@pytest.mark.parametrize("target", [(1, 7, 1, 7), (4, 4, 1, 7), (5, 6, 2, 3)])
def test_exact_known_support_one_sweep_and_205_agreement(target):
    x = _grid(4)
    start = tuple((j, 4) for j in range(4))
    truth = tuple(enumerate(target))
    y = .5 + .3*_direct(x, truth)
    old = r.sweep.sweeps(x, y, np.arange(4), np.random.default_rng(42))
    for k in (1, 2):
        cuts, s = r._sweep(x, y, start, k, np.random.default_rng(42))
        assert cuts == truth and list(dict(cuts).values()) == old[k-1].tolist()
        np.testing.assert_array_equal(s, _direct(x, truth))


@pytest.mark.parametrize("case", ["random", "quarter", "main", "null"])
def test_append_checks_all_columns_and_cuts_and_only_accepts_a_strict_gain(case):
    x, y, _, _ = r.sample(case, 512, 0)
    for selected in (((5, 4),), ((1, 2), (3, 5), (7, 6))):
        s = r.sign(x, selected)
        choice = r._append(x, y, selected, s, np.random.default_rng(2))
        alternatives = {(j, k): _gain(y, _direct(x, (*selected, (j, k))))
                        for j in range(8) if j not in dict(selected) for k in range(1, 8)}
        if max(alternatives.values()) > _gain(y, s):
            assert choice in alternatives and alternatives[choice] == pytest.approx(max(alternatives.values()))
        else:
            assert choice is None


def test_ties_keep_threshold_and_stop_growth():
    x = _grid(2)
    start = ((1, 2),)
    fit = r.fit(x, np.zeros(x.shape[1]), start, "grow1", 2, [17])
    assert fit["added"] == [] and fit["cuts"] == start and fit["train_gain"] == 0.
    assert fit["checks"] == 8 + 14 + 49


@pytest.mark.parametrize("truth,amplitude", [((), 0.), (((0, 7),), .08), (((0, 4), (1, 1)), .3)])
def test_fresh_population_loss_and_gain_by_full_integration(truth, amplitude):
    x = _grid(3)
    p = .5 + amplitude*_direct(x, truth)
    for cuts in (((0, 4), (1, 1)), ((0, 2), (2, 5)), ((0, 1),), ((2, 4),)):
        s = _direct(x, cuts)
        alpha, beta, intercept = .4, -.8, -.3
        z = alpha+beta*s
        gain, risk, constant = r.population(truth, amplitude, cuts, alpha, beta, intercept)
        assert gain == pytest.approx(_gain(p, s), abs=1e-14)
        assert risk == pytest.approx(np.mean(np.logaddexp(0., z)-p*z), abs=1e-14)
        assert constant == pytest.approx(np.mean(np.logaddexp(0., intercept)-p*intercept), abs=1e-14)


def test_final_coefficients_solve_penalized_equations_and_no_worse_in_sample():
    x, y, _, _ = r.sample("random", 512, 4)
    row = r.trial(("random", 512, 4))
    for method, k in product(r.METHODS, r.PASSES):
        fit = row["fits"][f"{method}_{k}"]
        s = _direct(x, fit["cuts"])
        residual = y-.5-.25*(fit["alpha"]+fit["beta"]*s)
        assert abs(residual.mean()) < 1e-14
        assert abs((residual*s).mean()-.01*fit["beta"]) < 1e-14
        assert fit["train_gain"] == pytest.approx(_gain(y, s), abs=1e-14)
        assert fit["train_gain"] >= _gain(y, _direct(x, fit["start"]))-1e-14
        if method == "growall":
            assert fit["train_gain"] >= row["fits"][f"seedall_{k}"]["train_gain"]


def test_small_replay_and_negative_checks(monkeypatch):
    monkeypatch.setattr(r, "REPS", 2)
    monkeypatch.setattr(r, "SIZES", (512,))
    monkeypatch.setattr(r, "CASES", ("median", "null"))
    data = r.render(1)
    assert data == r.render(1)
    records = list(map(json.loads, data["simulation.jsonl"].splitlines()))
    rows = list(r.aggregate(iter(records)))
    assert len(rows) == 20
    assert all(v["exact"] is None and v["share"] is None and v["pop_gain"] == 0
               for v in rows if v["case"] == "null")
    broken = deepcopy(records)
    broken[0]["fits"]["grow1_1"]["checks"] += 1
    with pytest.raises(ValueError, match="number of scores"):
        list(r.aggregate(iter(broken)))
    with pytest.raises(ValueError, match="Unpaired"):
        list(r.aggregate(iter(records[::-1])))
    with pytest.raises(ValueError, match="workers"):
        list(r.generate(5))
