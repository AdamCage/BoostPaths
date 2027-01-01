"""Independent checks for the conditional variance-component experiment."""
import csv
from itertools import product

import numpy as np
import pytest

from research.strand261 import simulation as sim


def test_frozen_design_and_identifiability_after_alias_collapse():
    sim.check_plan()
    keys, new, ids = sim.design()
    assert keys.shape == (1536, 6) and new.shape == (4096, 6) and len(ids) == 5760
    levels, counts = np.unique(np.bincount(ids), return_counts=True)
    np.testing.assert_array_equal(levels, [1, 2, 4, 8])
    np.testing.assert_array_equal(counts, 384)
    for x in (keys, new):
        np.testing.assert_array_equal(x[:, 0]+x[:, -1], 23)
        np.testing.assert_array_equal(x[:, 3], 8*x[:, 0]+x[:, 2])
    gram, _ = sim.moments(keys, np.zeros(len(keys)), np.arange(len(keys)))
    assert np.linalg.matrix_rank(gram) == np.linalg.matrix_rank(gram[:5, :5]) == 5
    mean = gram @ [.0324, 0., 0., .0196, 0., 0.]
    np.testing.assert_allclose(np.linalg.pinv(gram) @ mean, [.0162, 0., 0., .0196, 0., .0162],
                               atol=1.e-13)


def test_expected_signal_by_enumeration_of_all_relevant_random_effects():
    # Three distinct cells on two parent keys, including one pair of groups
    # with identical keys. Bernoulli products factor between distinct groups.
    keys = np.array([[0, 0, 0, 0], [0, 0, 1, 1], [1, 0, 0, 8], [0, 0, 1, 1]])
    values = []
    for a, b, c, d, e in product((-1, 1), repeat=5):
        values.append(sim.probability(keys, np.array([a, b]), np.array([c, d]+[0]*6+[e]), "signal"))
    probs = np.asarray(values)
    expected = (.25 + .0324*np.equal.outer(keys[:, 0], keys[:, 0])
                + .0196*np.equal.outer(keys[:, 3], keys[:, 3]))
    np.testing.assert_allclose(probs.T @ probs/len(probs), expected, atol=1.e-14)
    np.testing.assert_array_equal(sim.probability(keys, None, None, "null"), .5)


def test_grand_control_against_explicit_ordered_pairs():
    keys = sim.design()[0][:24]
    i, j = np.nonzero(~np.eye(len(keys), dtype=bool))
    match = (keys[i] == keys[j]).astype(float)
    match -= match.mean(axis=0)
    pooled = sim.Grand(keys)
    np.testing.assert_allclose(pooled.gram, match.T @ match, atol=1.e-11)
    for shift in (0., -.5):
        y = np.arange(len(keys)) % 2 + shift
        np.testing.assert_allclose(pooled.rhs(y), match.T @ (y[i]*y[j]), atol=1.e-12)


def test_decoder_agrees_with_augmented_least_squares():
    keys, new, _ = sim.design()
    keys, new = keys[:50], new[:30]
    decoder = sim.Decoder(keys, new)
    y = (np.arange(len(keys)) % 3 == 0).astype(float)
    theta = np.array([.0324, 0., .02, 0., 0.])
    table = np.column_stack([np.eye(sim.WIDTHS[k])[np.vstack([keys, new])[:, k]]
                             for k in (0, 2)])
    table -= table[:len(keys)].mean(0)
    extra = np.diag(np.sqrt(.25/np.repeat([.0324, .02], [24, 8])))
    coef = np.linalg.lstsq(np.vstack([table[:len(keys)], extra]),
                           np.r_[y-y.mean(), np.zeros(32)], rcond=None)[0]
    actual = decoder.predict(y.mean(), decoder.response(y), theta)
    np.testing.assert_allclose(actual, np.clip(y.mean()+table[len(keys):] @ coef, 0., 1.), atol=1.e-13)
    np.testing.assert_array_equal(decoder.predict(y.mean(), decoder.response(y), np.zeros(5)), y.mean())


@pytest.mark.skipif(not sim.CSV.exists(), reason="Run python -m research.strand261.simulation")
def test_published_summaries_and_paired_differences():
    with sim.CSV.open(encoding="ascii", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [(r["scenario"], r["method"]) for r in rows] == list(product(sim.SCENARIOS, sim.METHODS))
    for scenario in sim.SCENARIOS:
        data = {r["method"]: r for r in rows if r["scenario"] == scenario}
        assert float(data["truth"]["l1"]) == 0.
        assert float(data["zero"]["l1"]) == (.052 if scenario == "signal" else 0.)
        for r in data.values():
            assert r["plan_sha256"] == sim.PLAN_SHA and int(r["repeats"]) == sim.REPEATS
            for key in ("l1", "regret"):
                assert float(r[key]) >= 0. and float(r["se_"+key]) >= 0.
                diff = float(r[key])-float(data["full"][key])
                assert abs(float(r["delta_"+key])-diff) < 2.e-12
