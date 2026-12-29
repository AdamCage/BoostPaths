"""070. Independent controls for the projected pair expert and its admission."""

import math
from collections import defaultdict
from itertools import pairwise, product
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.special import betaln, expit
from sklearn.base import clone, is_classifier
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import StratifiedKFold
from sklearn.utils import get_tags

from boostpaths import pursuit_base as base
from boostpaths import pursuit_search as search
from boostpaths import pursuitpair as pp
from boostpaths.blendpair import BlendPairBoost
from boostpaths.pairboost import paths
from boostpaths.pursuitpair import PursuitPairBoost


def close(a, b):
    np.testing.assert_allclose(a, b, atol=2e-12, rtol=0)


def xor():
    rng = np.random.default_rng(7041)
    x = rng.normal(size=(96, 7))
    x[:, [1, 5]] = np.tile(list(product([0.0, 1.0], repeat=2)), (24, 1))
    y = (x[:, 1] != x[:, 5]).astype(float)
    folds = list(StratifiedKFold(3, shuffle=True, random_state=17).split(x, y))
    query = rng.normal(size=(23, 7))
    query[:, [1, 5]] = query[:, [1, 5]] > 0
    return x, y, folds, query


def origin(y):
    return math.log((sum(y) + 0.5) / (len(y) - sum(y) + 0.5))


@pytest.mark.parametrize("p", [13, 61])
def test_nomination_by_leaf_energy_and_newton_score(p):
    """Reconstruct both rankings from raw splits and leaf values, ignoring trace."""
    rng = np.random.default_rng(7060)
    x = rng.normal(size=(64, p))
    y = rng.integers(2, size=len(x)).astype(float)
    x[:, 0] = 3
    x[:, 1] = x[:, 1] > 0
    x[:, 2] = 1 - x[:, 1]
    x[:, 4] = x[:, 1]
    keep = np.array([1, 3, *range(5, p)])
    energy, gain = defaultdict(float), defaultdict(float)
    for model in paths(x[:, keep], y, 17, "fresh", members=2):
        z = np.full(len(y), origin(y))
        for t, (a, b, u, v) in enumerate(model.splits):
            ids = np.zeros(len(x), dtype=int)
            if a >= 0:
                i = keep[model.active[a]]
                ids += x[:, i] > model.cuts[a][u]
            if b >= 0:
                j = keep[model.active[b]]
                ids += 2 * (x[:, j] > model.cuts[b][v])
                key = tuple(sorted((i, j)))
                energy[key] += np.mean(model.values[t, 1, ids] ** 2)
                prob = expit(z)
                g = np.bincount(ids, weights=prob - y)
                h = np.bincount(ids, weights=prob * (1 - prob))
                gain[key] += np.sum(g**2 / (h + 1))
            z += model.values[t, 0, ids] + model.values[t, 1, ids]
    chosen = []
    for rank in range(len(energy)):
        for scores in (energy, gain):
            key = sorted(scores, key=lambda pair: (-scores[pair], pair))[rank]
            if key not in chosen:
                chosen.append(key)
        if len(chosen) >= 8:
            break
    actual = search.nominate(x, y, 17)
    assert len(set(actual)) == len(actual) == 8
    assert actual == tuple(chosen[:8])
    assert all(0 <= i < j < p and i in keep and j in keep for i, j in actual)


def manual_design(train, query, pairs):
    """Compute standardized values and empirical midranks one column at a time."""
    features = {}
    for j in {k for pair in pairs for k in pair}:
        col = train[:, j]
        vals = []
        for v in query[:, j]:
            centered = (v - col.mean()) / col.std()
            rank = (np.sum(col < v) - np.sum(col > v)) / len(col)
            vals.append(0.5 * (min(3, max(-3, centered)) + math.sqrt(3) * rank))
        features[j] = np.asarray(vals)
    out = []
    for a, b in [(1, 1), (1, -1), (2, 1), (2, -1), (1, 2), (1, -2)]:
        out.extend(a * features[i] + b * features[j] for i, j in pairs)
    out.extend(features[i] * features[j] for i, j in pairs)
    return np.column_stack(out)


def scalar_stumps(train, y, query):
    """Enumerate the Beta-Bernoulli alternatives and average probabilities."""

    def evidence(labels):
        count = labels.sum()
        return betaln(0.5 + count, 0.5 + len(labels) - count) - betaln(0.5, 0.5)

    def estimate(labels):
        return (labels.sum() + 0.5) / (len(labels) + 1)

    null = evidence(y)
    options = []
    for j, col in enumerate(train.T):
        levels = np.unique(col)
        current = []
        for lo, hi in pairwise(levels):
            left = col <= lo
            if min(left.sum(), (~left).sum()) < 3:
                continue
            score = math.exp(evidence(y[left]) + evidence(y[~left]) - null)
            pred = np.where(
                query[:, j] <= (lo + hi) / 2, estimate(y[left]), estimate(y[~left])
            )
            current.append((score, pred))
        if current:
            options.append(current)
    numerator = np.full(len(query), estimate(y))
    denominator = 1.0
    for feature in options:
        for score, pred in feature:
            mass = score / (len(options) * len(feature))
            numerator += mass * pred
            denominator += mass
    return numerator / denominator


def test_projection_transform_and_posterior_with_ties_and_outside_queries():
    rng = np.random.default_rng(74)
    x = rng.integers(-4, 5, size=(42, 8)).astype(float)
    y = rng.integers(2, size=len(x))
    query = np.vstack((x[:5], rng.normal(size=(8, 8)), np.full((1, 8), 100.0)))
    pairs = ((3, 7), (0, 3), (2, 6))
    fit = search.Projections.fit(x, y, pairs)
    assert fit.pairs == pairs
    z = fit.transform(x)
    q = fit.transform(query)
    close(z, manual_design(x, x, pairs))
    close(q, manual_design(x, query, pairs))
    assert q.shape == (len(query), 7 * len(pairs))
    close(expit(fit.margin(query)), scalar_stumps(z, y, q))
    # Neither the empirical ranks nor the normalizations use other query rows.
    close(fit.margin(query)[::-1], fit.margin(query[::-1]))
    close(fit.margin(query)[:1], fit.margin(query[:1]))
    assert search.Projections.fit(x, y, ()) is None


@pytest.mark.parametrize("kind", ["quarter", "half"])
def test_aggregate_by_explicit_bernoulli_likelihood(kind):
    rng = np.random.default_rng(7002)
    z = rng.normal(size=(51, 7))
    y = rng.integers(2, size=len(z))
    grid, prior = base.grid()
    assert grid.shape == (49, 7) and len(prior) == len(grid)
    assert np.all(grid >= 0) and np.all(prior > 0)
    close(grid[0], 0)
    close(grid[1:].sum(axis=1), np.repeat([0.3, 0.6, 0.9, 1.15, 1.5, 2], 8))
    close(prior.sum(), 1)
    assert prior[0] == 0.08
    scale = 0.25 if kind == "quarter" else 0.5
    posterior = []
    for weight, mass in zip(grid, prior, strict=True):
        p = expit(z @ weight + origin(y))
        likelihood = math.prod(np.where(y, p, 1 - p))
        posterior.append(mass * likelihood**scale)
    co, intercept = base.aggregate(y, z, kind)
    close(co, np.average(grid, axis=0, weights=posterior))
    close(intercept, origin(y))
    if kind == "quarter":
        blend, b = base.aggregate(y, z, "blend")
        classic, c = base.classic(y, z)
        close(blend, (classic + co) / 2)
        close(b, (c + intercept) / 2)


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_vote_scores_quadratic_step_and_likelihood_odds(sign):
    y = np.arange(32) % 2
    anchor = np.linspace(-0.2, 0.3, len(y))
    expert = sign * (2 * y - 1) * np.linspace(0.25, 2, len(y))
    d = expert - anchor
    vote = search.assess(y, anchor, expert)
    score = sum(d * (y - expit(anchor)))
    radius = sum(d**2) / 4
    close(vote.score, score)
    close(vote.radius, radius)
    for rule, penalty in [("plain", 0), ("soft", 0.5), ("strict", 1)]:
        raw = (score - penalty * math.sqrt(radius)) / (radius + 4)
        close(vote.weight(rule), max(0.0, min(1.0, raw)))
    grid = np.array([0.25, 0.5, 0.75, 1.0])
    ratios = []
    for weight in grid:
        base_p = expit((2 * y - 1) * anchor)
        alt_p = expit((2 * y - 1) * (anchor + weight * d))
        ratios.append(math.prod(alt_p / base_p))
    w = max(0.0, 1 - 4 / sum(ratios)) * np.average(grid, weights=ratios)
    close(vote.weight("odds"), w)
    assert (
        0 <= vote.weight("strict") <= vote.weight("soft") <= vote.weight("plain") <= 1
    )
    assert vote.weight("off") == 0 and vote.weight("force") == 1
    assert search.Vote(2.0, 4.0, 0.0).weight("strict") == 0
    assert search.Vote(np.nextafter(2.0, np.inf), 4.0, 0.0).weight("strict") > 0
    assert search.Vote(100, 4, 0.0).weight("strict") == 1


def test_extreme_or_identical_experts_have_bounded_weights():
    y = np.arange(24) % 2
    a = 1_000.0 * (2 * y - 1)
    for anchor, pair in ((a, -a), (-a, a), (a, a)):
        vote = search.assess(y, anchor, pair)
        assert all(0 <= vote.weight(k) <= 1 for k in search.RULES)
    assert vote == search.Vote(0, 0, 0)


@pytest.mark.parametrize("n", [64, 128])
def test_identical_experts_zero_curvature_and_no_strict_recheck(n):
    z = np.zeros(n)
    vote = search.assess(np.arange(n) % 2, z, z)
    assert vote.score == vote.radius == 0
    for rule in ("plain", "soft", "strict"):
        assert vote.weight(rule) == 0


def test_zero_radius_must_not_trigger_odds_refit_by_roundoff():
    # A tiny positive weight would still trigger an unnecessary full-data fit.
    z = np.zeros(64)
    vote = search.assess(np.arange(64) % 2, z, z)
    assert vote.radius == 0
    assert vote.weight("odds") == 0


def test_heldout_block_labels_cannot_change_its_raw_columns_or_nominees():
    x, y, folds, _ = xor()
    cv, expert, pairs = pp.heldout(x, y, folds, 17)
    assert cv.shape == (len(y), 7) and len(pairs) == 3
    for k, (a, v) in enumerate(folds):
        edited = y.copy()
        edited[v] = 1.0
        other, pred, proposed = pp.heldout(x, edited, folds, 17)
        np.testing.assert_array_equal(other[v], cv[v])
        np.testing.assert_array_equal(pred[v], expert[v])
        assert proposed[k] == pairs[k]
        seed = 17 + 8192 * k
        xx, yy = x[a], y[a]
        close(cv[v], base.Basis.fit(xx, yy, seed).matrix(x[v]))
        assert pairs[k] == search.nominate(xx, yy, seed)
        fitted = search.Projections.fit(xx, yy, pairs[k])
        close(expert[v], fitted.margin(x[v]) - origin(yy))
    # The final calibration and admission vote may use all training labels.
    model = PursuitPairBoost(seed=17).fit(x, y, folds=folds)
    assert model.proposals_ == pairs
    expected = search.assess(y, cv @ model.coef_ + model.intercept_, expert + origin(y))
    close(model.vote_.score, expected.score)
    close(model.vote_.radius, expected.radius)
    close(model.vote_.odds_weight, expected.odds_weight)


@pytest.mark.parametrize("response", ["step", "xor", "weak"])
def test_classic_off_equals_blend_off(response):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(64, 7))
    y = (x[:, 1] > 0).astype(float)
    query = rng.normal(size=(19, 7))
    if response == "xor":
        x, y, _, query = xor()
    if response == "weak":
        y = (x[:, 2] + rng.normal(size=len(x)) > 0.9).astype(float)
    ref = BlendPairBoost(seed=17, policy="off").fit(x, y)
    expected = ref.decision_function(query)
    if response == "step":
        _, linear, stump, _ = ref.predict_components(query).T
        assert ref.simple_weight_ > 0 and np.ptp(stump) > 1 and np.ptp(linear) > 0.001
    if response == "xor":
        assert ref.simple_weight_ == 0
    for rule in ("off", "strict", "force"):
        model = PursuitPairBoost(seed=17, base="classic", rule=rule).fit(x, y)
        close(model.base_margin(query), expected)
        if rule == "off":
            close(model.decision_function(query), expected)
            assert model.target_ is None and model.target_weight_ == 0


@pytest.mark.parametrize("rule", search.RULES)
def test_policy_call_counts_and_convex_combination(monkeypatch, rule):
    x, y, folds, query = xor()
    nominate = Mock(wraps=pp.nominate)
    review = Mock(wraps=pp.review)
    project = Mock(wraps=search.Projections.fit)
    monkeypatch.setattr(pp, "nominate", nominate)
    monkeypatch.setattr(pp, "review", review)
    monkeypatch.setattr(search.Projections, "fit", project)
    model = PursuitPairBoost(seed=17, rule=rule).fit(x, y, folds=iter(folds))
    check = rule not in {"force", "off"}
    assert review.call_count == len(model.proposals_) == (3 if check else 0)
    if check:
        for i, (a, v) in enumerate(folds):
            xx, yy, query_fold, seed = review.call_args_list[i].args
            np.testing.assert_array_equal(xx, x[a])
            np.testing.assert_array_equal(yy, y[a])
            np.testing.assert_array_equal(query_fold, x[v])
            assert seed == 17 + 8192 * i
    else:
        assert model.vote_ == search.Vote(0, 0, 0)
    w = model.vote_.weight(rule)
    assert 0 <= w <= 1 and (w > 0) == (rule != "off")
    assert w == model.target_weight_ and model.replay_ == (w > 0)
    assert nominate.call_count == int(w > 0)
    assert project.call_count == review.call_count + int(w > 0)
    z = model.base_margin(query)
    if w:
        assert nominate.call_args.args[2] == 17 + 24576
        xx, yy, chosen = project.call_args.args
        np.testing.assert_array_equal(xx, x)
        np.testing.assert_array_equal(yy, y)
        assert chosen == model.pairs_ == model.target_.pairs
        assert (1, 5) in chosen
        alternative = model.target_.margin(query)
        z = (1 - w) * z + w * alternative
    else:
        assert model.pairs_ == () and model.target_ is None
    close(model.decision_function(query), z)
    close(model.predict_proba(query), np.column_stack((expit(-z), expit(z))))
    np.testing.assert_array_equal(model.predict(query), z > 0)


def test_automatic_refusal_skips_full_nomination_and_second_fit(monkeypatch):
    x, y, folds, query = xor()
    refuse = search.Vote(2.0, 4.0, 0.5)
    monkeypatch.setattr(pp, "assess", Mock(return_value=refuse))
    forbidden = Mock(side_effect=AssertionError("Unnecessary full-data search"))
    monkeypatch.setattr(pp, "nominate", forbidden)
    project = Mock(wraps=search.Projections.fit)
    monkeypatch.setattr(search.Projections, "fit", project)
    model = PursuitPairBoost(seed=17).fit(x, y, folds=folds)
    forbidden.assert_not_called()
    assert [len(call.args[0]) for call in project.call_args_list] == [64] * 3
    assert model.pairs_ == () and model.target_ is None
    assert not model.replay_ and model.target_weight_ == 0
    np.testing.assert_array_equal(
        model.decision_function(query), model.base_margin(query)
    )


@pytest.mark.parametrize("kind", base.BASES)
def test_determinism_cloning_query_isolation_and_api(kind):
    x, y, folds, query = xor()
    model = PursuitPairBoost(seed=np.int64(17), base=kind, rule="soft")
    assert is_classifier(model) and not get_tags(model).classifier_tags.multi_class
    assert model.get_params() == {"seed": 17, "base": kind, "rule": "soft"}
    with pytest.raises(NotFittedError):
        model.predict_proba(query)
    snapshot = x.copy(), y.copy(), query.copy()
    assert model.fit(x, y, folds=folds) is model
    expected = model.decision_function(query)
    assert model.n_features_in_ == x.shape[1] and model.coef_.shape == (7,)
    np.testing.assert_array_equal(model.classes_, [0, 1])
    assert np.isfinite(expected).all()
    close(model.decision_function(query[::-1]), expected[::-1])
    close(model.decision_function(query[:1]), expected[:1])
    close(model.decision_function(np.vstack((query, x)))[: len(query)], expected)
    for a, b in zip(snapshot, (x, y, query), strict=True):
        np.testing.assert_array_equal(a, b)
    other = clone(model)
    with pytest.raises(NotFittedError):
        other.base_margin(query)
    other.fit(x, y)
    assert other.pairs_ == model.pairs_ and other.proposals_ == model.proposals_
    assert other.vote_ == model.vote_ and other.target_weight_ == model.target_weight_
    np.testing.assert_array_equal(other.decision_function(query), expected)


def test_no_eligible_pair_and_refit_reset_when_labels_are_rare():
    x, y, folds, q = xor()
    model = PursuitPairBoost(rule="force", seed=17).fit(x, y, folds=folds)
    assert model.target_ is not None and model.pairs_ and model.replay_
    one = np.column_stack((x[:, 1], 1 - x[:, 1], np.ones(len(x))))
    result, pairs = search.review(one, y, one[:12], 17)
    assert pairs == () and not np.any(result)
    assert model.fit(one, y) is model
    assert not model.fallback_ and model.anchor_ is not None
    assert model.pairs_ == () and not model.replay_ and model.target_weight_ == 0
    assert model.target_ is None
    for npos in (0, 2, 94, 96):
        model.fit(x[:, :2], np.arange(len(y)) < npos)
        assert model.fallback_ and not model.replay_
        assert model.anchor_ is model.target_ is None
        assert model.proposals_ == model.pairs_ == ()
        assert model.target_weight_ == 0 and not model.coef_.any()
        assert model.vote_ == search.Vote(0, 0, 0)
        close(model.predict_proba(q[:, :2])[:, 1], (npos + 0.5) / (len(y) + 1))
        with pytest.raises(ValueError):
            model.predict(q)
    model.fit(x, y)
    assert model.target_ is not None and model.replay_ and not model.fallback_


@pytest.mark.parametrize(
    "options",
    [
        {"base": "off"},
        {"base": None},
        {"rule": "blended"},
        {"rule": None},
        {"seed": -2},
        {"seed": True},
        {"seed": 2.5},
    ],
)
def test_invalid_options(options):
    x, y, _, _ = xor()
    with pytest.raises(ValueError):
        PursuitPairBoost(**options).fit(x, y)


def test_invalid_training_folds_and_queries():
    model = PursuitPairBoost()
    x, y, folds, q = xor()
    for xx, yy in (
        (x[:8], y[:8]),
        (x[:, 0], y),
        (x[:, :0], y),
        (np.full_like(x, np.nan), y),
        (x, y[:-1]),
        (x, y[:, None]),
        (x, y + 1),
        (x, np.full_like(y, np.inf)),
    ):
        with pytest.raises(ValueError):
            model.fit(xx, yy)
    a, v = folds[0]
    for bad in (folds[:2], [folds[0]] * 3, [(a, np.r_[a[0], v[1:]]), *folds[1:]]):
        with pytest.raises(ValueError):
            model.fit(x, y, folds=bad)
    with pytest.raises(ValueError, match="Both classes"):
        model.fit(x, np.isin(np.arange(len(y)), v), folds=folds)
    model.fit(x, y)
    for invalid in (q[:, 1:], q[:, 0], q[:0], np.full_like(q, np.nan)):
        with pytest.raises(ValueError):
            model.predict(invalid)
