"""Independent synthetic checks for the validation vote and its ambiguity sets."""

from math import sqrt
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import betainc, betaincinv, expit, log_expit

from boostpaths.corner_paths import CornerBoost, CornerVote
from boostpaths.corner_paths.vote import integrate, lower, stability


def _chain():
    # Rows 0 and 1 belong to the same class. Row 2 has no peers.
    # On row 0 the four lines have slopes 0,-2,-4,-6 and intercepts
    # 64,64.5,65.5,67. The other two rows always favor proposal 0.
    # All losses are large enough for softplus(x) to round to x.
    f = np.array([[64., 61.5, 59.5, 58.],
                  [64., 67.5, 71.5, 76.],
                  [-64., -64.5, -65.5, -67.]])
    return f, np.array([0, 0, 1])


def test_chain_with_three_switches_and_singleton():
    f, y = _chain()
    v = integrate(f, y)
    np.testing.assert_array_equal(v.low[0], [0., .25, .5, .75])
    np.testing.assert_array_equal(v.high[0], [.25, .5, .75, 1.])
    np.testing.assert_array_equal(v.high[1:], [[1., 0., 0., 0.]]*2)
    np.testing.assert_array_equal(v.slopes[2], np.zeros(4))
    np.testing.assert_allclose(v.weights, [3/4, 1/12, 1/12, 1/12], rtol=0, atol=1e-15)
    assert v.switches == 3
    # Each kink reduces the slope by two. Compute the area identity
    # independently of the model weights or implementation's regret.
    area = sum(2*t*(1-t) for t in (1/4, 1/2, 3/4))/3
    assert v.regret == pytest.approx(area)
    assert v.regret == pytest.approx(5/12)
    assert v.bound == pytest.approx(1/2)
    assert -lower(v, -v.losses[None])[0] - min(v.losses) <= 2*v.bound + 1e-13


def test_a_tie_at_a_single_point_is_invisible_to_continuous_laws():
    # On the first ray, candidate 0 ties for the minimum only at 1/2.
    # Even though it has index zero, no continuous law can give it mass.
    f = np.array([[62., 64., 60.], [68., 64., 72.], [-65., -64., -66.]])
    v = integrate(f, [0, 0, 1])
    np.testing.assert_allclose(v.weights, [0., 5/6, 1/6], atol=1e-15)
    assert v.switches == 1
    assert lower(v, [[-100., 1., 1.]])[0] == pytest.approx(1.)
    # Candidate 2 can get arbitrarily close to all row-0 mass from the right.
    assert -lower(v, [[0., 0., -1.]])[0] == pytest.approx(1/3)


def test_continuous_extremizing_sequence_and_signed_rank_radius():
    f, y = _chain()
    v = integrate(f, y)
    costly = np.array([0., 1., 1., 1.])
    # On ray 0, the free region ends at 1/4. For costly probability p,
    # 1/2 = E[u] <= (1-p)/4 + p, hence p >= 1/3. Other rows cost zero.
    assert lower(v, costly[None])[0] == pytest.approx(1/9)
    assert -lower(v, -costly[None])[0] == pytest.approx(1/3)
    # A signed field competes against a positive outsider of magnitude 2.
    a = np.array([[5.]*4, [-4.]*4, -(2 + costly - 1/6), [2.]*4, [0.]*4])
    # Nominal margin 1/12, infimum -1/18.
    assert stability(v, a, slack=0) == pytest.approx(3/5)
    assert stability(v, a, slack=1/24) == pytest.approx(3/10)
    gaps = []
    for eps in (1/8, 1/64, 1/4096, 1/65536):
        # Continuous densities given by translating and scaling Beta(2,2)
        # to [1/4-eps,1/4] and [1-eps,1]. Each lies within one winning cell.
        right_mass = (.5 - (.25-eps/2)) / .75
        assert (1-right_mass)*(.25-eps/2)+right_mass*(1-eps/2) == pytest.approx(.5)
        tilted = np.array([1-right_mass/3, 0., 0., right_mass/3])
        gaps.append(costly @ tilted - 1/9)
    assert np.all(np.diff(gaps) < 0) and gaps[-1] > 0
    assert gaps[-1] < 4e-6
    for radius, expected in ((.599, {0, 1, 2}), (.601, {0, 1, 3})):
        score = a @ ((1-radius)*v.weights+radius*tilted)
        assert set(np.argsort(-abs(score))[:3]) == expected


def test_conditional_laws_can_hurt_while_any_shared_law_cancels():
    # On rays 0 and 2, the winner jumps from 0 to 1 and 2 respectively
    # at exactly 1/4. The other three rays have no switches.
    y = np.array([0, 0, 1, 1, 1])
    loss = np.tile([64., 64.75, 64.75], (5, 1))
    loss[:2, 1] += [-7.5, 7.5]
    loss[2:, 2] += [-5., 2.5, 2.5]
    v = integrate(loss*(1-2*y[:, None]), y)
    np.testing.assert_array_equal(v.low[[0, 2], [1, 2]], [.25, .25])
    np.testing.assert_allclose(v.weights, [.7, .15, .15], rtol=0, atol=1e-14)
    contrast = np.array([0., -1., 1.])
    assert contrast @ v.weights == pytest.approx(0.)
    # For any common continuous density the two tail probabilities are
    # equal. With row-specific laws, each can separately approach 1 or 1/3.
    # Opposite contrasts require incompatible minimizing laws.
    bounds = lower(v, [contrast, -contrast, np.zeros(3)])
    np.testing.assert_allclose(bounds, [-2/15, -2/15, 0.], rtol=0, atol=1e-14)


@pytest.mark.parametrize("negative,positive,scale", [
    (1, 2, 0.), (2, 1, .34), (1, 12, 1.), (14, 2, 1.5),
    (7, 5, .47), (3, 9, 1.), (9, 4, 2.4),
])
def test_direct_row_measure_midpoint_quadrature(negative, positive, scale):
    # Form the actual weights of every observation, without reading the
    # implementation's slopes, amplitudes, losses or candidate intervals.
    rng = np.random.default_rng([251, negative, positive])
    n, samples = negative+positive, 4096
    y = rng.permutation(np.arange(n) < positive).astype(int)
    f = rng.normal(size=(n, 6))
    cost = -log_expit((2*y[:, None] - 1)*f)
    u = (np.arange(samples)+.5)/samples
    total = np.zeros(6)
    for i in range(n):
        here = y == y[i]
        d = int(here.sum())
        moved = u * min(d, scale*sqrt(3*n*d/(d+1)))
        w = np.ones((samples, n))
        w[:, here] -= (moved/d)[:, None]
        w[:, i] += moved
        np.testing.assert_allclose(w[:, here].sum(axis=1), d, atol=1e-13)
        total += np.bincount((w @ cost).argmin(axis=1), minlength=6)
    v = integrate(f, y, scale)
    # Each winner's region on each ray is an interval. The error in a
    # midpoint count is at most one grid cell per interval.
    np.testing.assert_allclose(v.weights, total/(n*samples), rtol=0, atol=1/samples+1e-14)
    # Swapping class names and reversing logits must preserve the partition.
    other = integrate(-f, 1-y, scale)
    np.testing.assert_array_equal(v.weights, other.weights)
    assert v.switches == other.switches


def test_matching_covariance_does_not_match_winner_probability(monkeypatch):
    from research.corner251 import search

    f, y = _chain()
    v = integrate(f, y)
    # Row weights equal (1+X,1-X,1). X is the equal mixture of U[-1,0],
    # a point mass at zero, and U[0,1]. In the matched bootstrap X=2*B-1
    # for B ~ Beta(7/4,7/4). Both laws have variance 2/9.
    alpha = 7/4
    assert 1/(2*alpha+1) == pytest.approx((2/3)*(1/3))
    cdf = betainc(alpha, alpha, [.625, .75, .875])
    exact = np.diff(np.r_[0., cdf, 1.])
    assert abs(exact[0]-v.weights[0]) > .05

    # Integrate the production bootstrap over equal-probability cells,
    # replacing only the random inputs. The radial Gamma factor cancels.
    class Quantiles:
        offset = 0

        def gamma(self, shape, *, size):
            count, width = size
            if width == 1:
                assert shape == pytest.approx(8.)
                return np.ones(size)
            assert width == 2 and shape == pytest.approx(alpha)
            p = (np.arange(count)+self.offset+.5)/search.l.DRAWS
            self.offset += count
            b = betaincinv(alpha, alpha, p)
            return np.column_stack([b, 1-b])

    q = Quantiles()
    monkeypatch.setattr(search.np.random, "default_rng", lambda seed: q)
    counts, _ = search.bootstrap(f.T, y)
    assert q.offset == search.l.DRAWS
    for k, row in enumerate(counts, 1):
        mass = np.diff(np.r_[0., cdf[:k-1], 1.])
        np.testing.assert_allclose(row, search.l.DRAWS*mass, rtol=0, atol=1.)


def test_reported_validation_regret_minus_ambiguity_is_excess_loss():
    from research.corner251.search import vote_info

    # Construct validation log losses with the same four-way chain but
    # moderate logits, so the Jensen gap is measurable and nonzero.
    f, y = _chain()
    loss = (abs(f)-54.)/5
    scores = (1-2*y[:, None])*np.log(np.expm1(loss))
    vote, row, _ = vote_info(y, list(scores.T))
    assert row["switches"] == 3
    w = np.array([3/4, 1/12, 1/12, 1/12])
    np.testing.assert_allclose(vote.weights, w, atol=2e-14, rtol=0)
    assert row["regret"] == pytest.approx(1/12)
    assert row["bound"] == pytest.approx(.1)
    p = expit(scores)
    mix = expit(scores @ w)[:, None]
    divergence = mix*np.log(mix/p) + (1-mix)*np.log((1-mix)/(1-p))
    ambiguity = (divergence @ w).mean()
    assert ambiguity > .001
    gap = row["validation"] - loss.mean(axis=0).min()
    assert gap == pytest.approx(row["regret"] - ambiguity, abs=1e-13)


def test_corner_vote_logit_pool_and_bernoulli_kl_direction(monkeypatch):
    f, _ = _chain()
    # Predictions for unseen queries. The last row stresses stable log
    # probabilities beyond the range of naive exponentiation.
    z = np.array([[-1., 1.5, .5, 2.], [4., -3., .5, -8.], [1000., -900., 2., -2.]])
    predictions = iter(np.vstack([f, z]).T)

    def fake_fit(self, x, y, *, eval_set):
        col = next(predictions)
        return SimpleNamespace(n_estimators_=1,
                               decision_function=lambda q: col[q[:, 0].astype(int)])

    # Freeze base predictions to isolate the public estimator's label coding,
    # validation vote and actual forecast from tree construction.
    monkeypatch.setattr(CornerBoost, "fit", fake_fit)
    m = CornerVote(trials=4).fit(np.arange(32.).reshape(-1, 1), np.tile(["a", "z"], 16),
                                 eval_set=(np.arange(3.)[:, None], ["a", "a", "z"]))
    q = np.arange(3., 6.)[:, None]
    w = np.array([3/4, 1/12, 1/12, 1/12])
    np.testing.assert_allclose(m.weights_, w, atol=1e-15)
    g = m.decision_function(q)
    np.testing.assert_allclose(g, z @ w, atol=1e-13)
    np.testing.assert_allclose(m.predict_proba(q)[:, 1], expit(g), rtol=0, atol=1e-15)
    assert np.max(abs(expit(g) - expit(z) @ w)) > .1
    # KL(Bernoulli(sigmoid(g)) || Bernoulli(sigmoid(z_j))) in nats.
    a = g[:, None]
    divergence = sum(expit(sign*a)*(log_expit(sign*a) - log_expit(sign*z))
                     for sign in (-1, 1))
    assert np.all(divergence >= -1e-14)
    for outcome in (-1, 1):
        ambiguity = (-log_expit(outcome*z)) @ w + log_expit(outcome*g)
        np.testing.assert_allclose(ambiguity, divergence @ w, atol=2e-13, rtol=1e-14)
    reverse = sum(expit(sign*z)*(log_expit(sign*z) - log_expit(sign*a))
                  for sign in (-1, 1))
    assert np.max(abs((divergence-reverse) @ w)) > .1
