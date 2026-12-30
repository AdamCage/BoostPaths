"""Enumerate all admissible terminal partitions and integrate their dense designs."""
from itertools import product
from math import fsum, log

import numpy as np
import pytest

from boostpaths.leaf_mixture import integrate


def _oracle(ids, fanout, g, h, ridge, power, prior):
    positions = [list(product(*(range(b) for b in fanout[:d]))) for d in range(len(fanout)+1)]
    nodes = sum(positions[:-1], [])
    leaves = positions[-1]
    obs = [leaves[i] for i, weight in zip(ids, h, strict=True) if weight > 0]
    active = [p for p in nodes if len({a[len(p)] for a in obs if a[:len(p)] == p}) > 1]

    def dense(terminals):
        design = np.array([[a[:len(p)] == p for p in terminals] for a in leaves], dtype=float)
        np.testing.assert_array_equal(design.sum(axis=1), 1)
        x = design[ids]
        precision = ridge*np.eye(len(terminals)) + power*x.T @ (h[:, None]*x)
        vector = power*x.T @ g
        mean = np.linalg.solve(precision, vector)
        score = (mean @ vector + len(terminals)*log(ridge) - np.linalg.slogdet(precision)[1])/2
        return design @ mean, score

    _, baseline = dense([()])
    masses, logits, split, probs = [], [], [], []
    for bits in product([False, True], repeat=len(active)):
        chosen = dict(zip(active, bits, strict=True))

        def reached(p):
            return all(chosen.get(p[:d], True) for d in range(len(p)))

        if any(flag and not reached(p) for p, flag in chosen.items()):
            continue
        prob = np.prod([prior if flag else 1-prior for p, flag in chosen.items() if reached(p)])
        if not prob:
            continue
        terminals = [p for p in nodes if reached(p) and not chosen.get(p, True)]
        terminals.extend(a for a in leaves if reached(a))
        output, score = dense(terminals)
        masses.append(log(prob) + score - baseline)
        logits.append(output)
        split.append([reached(p) and chosen.get(p, True) for p in nodes])
        probs.append(prob)
    assert fsum(probs) == pytest.approx(1.0, abs=1e-14)
    if fanout == (2, 3, 2) and len(active) == len(nodes) and 0 < prior < 1:
        assert len(probs) == 82
    z = np.logaddexp.reduce(masses)
    weight = np.exp(masses-z)
    return weight @ np.asarray(logits), weight @ np.asarray(split), [p in active for p in nodes], z


def _run(ids, fanout, ridge, power, prior):
    ids = np.asarray(ids, dtype=np.int64)
    rng = np.random.default_rng(184011)
    p = rng.uniform(.002, .998, len(ids))
    g = rng.integers(2, size=len(ids)) - p
    h = p*(1-p)
    expected = _oracle(ids, fanout, g, h, ridge, power, prior)
    result = integrate(ids, np.array(fanout, dtype=np.int64), g, h, ridge, power, prior)
    for i in [0, 1, 3]:
        np.testing.assert_allclose(result[i], expected[i], rtol=2e-11, atol=2e-12)
    np.testing.assert_array_equal(result[2], expected[2])
    assert np.all((result[1] >= 0) & (result[1] <= 1))
    return result


@pytest.mark.parametrize("ridge,power,prior", [
    (1., 1., .5), (.071, .37, .82), (3.4, .001, .01), (.14, .99, 1.-1e-7),
    (2., .7, 0.), (2., .7, 1.), (1., 0., .3)])
def test_dense_posterior_all_partitions(ridge, power, prior):
    ids = np.r_[np.arange(12), np.random.default_rng(184022).integers(12, size=47)]
    _, _, active, _ = _run(ids, (2, 3, 2), ridge, power, prior)
    assert active.all()


@pytest.mark.parametrize("fanout,ids", [
    ((2, 3, 2), [2, 2, 3, 6, 6, 8, 9]),
    ((2, 3, 2), [0, 0, 1, 3, 5, 5]),
    ((2, 3, 2), [2, 3, 8, 8, 9, 9]),
    ((2, 3, 2), [1, 1, 2, 2, 6, 11]),
    ((2, 3, 2), [9, 9, 9]),
    ((1, 2, 1, 3), [1, 1, 2, 4]),
    ((4, 2), []),
    ((), [0, 0]),
])
def test_transparent_nodes_and_mixed_arities(fanout, ids):
    _run(ids, fanout, .83, .67, .21)


def test_empty_leaf_only_inherits_earlier_stops():
    ids = np.array([0, 0, 2])
    fanout = np.array([2, 2])
    g, h = np.array([.4, .2, .5]), np.array([.24, .16, .25])
    step, retain, active, _ = integrate(ids, fanout, g, h, 2., .5, .4)
    np.testing.assert_array_equal(active, [True, False, False])
    np.testing.assert_allclose(retain, retain[0])
    stop = (1-retain[0]) * .5*g.sum()/(2 + .5*h.sum())
    assert 0 < stop < step[0]
    np.testing.assert_allclose(step[[1, 3]], stop)
    only = integrate(ids[:2], fanout, g[:2], h[:2], 2., .5, .4)
    np.testing.assert_array_equal(only[0][1:], 0.)
    assert only[3] == 0.


def test_large_signal_on_log_scale():
    ids = np.repeat([0, 1], 5000)
    step, retained, _, z = integrate(ids, np.array([2]), ids - .5, np.full(len(ids), .25), 1., 1., .1)
    assert np.isfinite(z) and z > 1000 and retained[0] == 1.
    np.testing.assert_allclose(step, [-2500/1251, 2500/1251])


@pytest.mark.parametrize("bad", [-1, 2])
def test_invalid_address_does_not_index_outside_tree(bad):
    with pytest.raises(ValueError, match="address"):
        integrate(np.array([bad]), np.array([2]), np.ones(1), np.ones(1), 1., 1., .5)
