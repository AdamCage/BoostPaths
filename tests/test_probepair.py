"""069. Direct controls for pair nomination, held-out soft weights and refits."""

import math
from collections import defaultdict
from itertools import combinations, product
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.special import expit
from sklearn.base import clone, is_classifier
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import StratifiedKFold
from sklearn.utils import get_tags

from boostpaths import pair_screen as screen
from boostpaths import probepair as probe
from boostpaths.blendpair import BlendPairBoost
from boostpaths.pairboost import paths
from boostpaths.probepair import ProbePairBoost


def xor():
    rng = np.random.default_rng(6901)
    x = rng.normal(size=(96, 9))
    x[:, [2, 6]] = np.tile(list(product([0.0, 1.0], repeat=2)), (24, 1))
    y = (x[:, 2] != x[:, 6]).astype(float)
    folds = list(StratifiedKFold(3, shuffle=True, random_state=17).split(x, y))
    q = rng.normal(size=(19, 9))
    q[:, [2, 6]] = q[:, [2, 6]] > 0
    return x, y, folds, q


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=2e-12)


def bitset(mask):
    return sum(1 << int(i) for i in np.flatnonzero(mask))


def brute_scan(x, y):
    """Direct Python partition counts, without boundaries or matrix products."""
    n, p = x.shape
    bins = 4 if p <= 128 else 2
    full, yes = (1 << n) - 1, bitset(y)
    seen, splits = set(), []
    for j, col in enumerate(x.T):
        levels = sorted(set(col))
        masks = [bitset(col <= t) for t in levels[:-1]]
        if len(levels) == 2:
            key = min(masks[0], full ^ masks[0])
            if key in seen:
                continue
            seen.add(key)
        if len(levels) > bins:
            selected = [
                min(masks, key=lambda a: abs(bins * a.bit_count() - n * k))
                for k in range(1, bins)
            ]
            masks = list(dict.fromkeys(selected))
        splits.extend((j, m) for m in masks)
    best, pair = -math.inf, None
    for (i, a), (j, b) in combinations(splits, 2):
        if i == j:
            continue
        cells = a & b, a & ~b, b & ~a, full ^ (a | b)
        sizes = [c.bit_count() for c in cells]
        if min(sizes) < 3:
            continue
        h = 4 / sum(1 / k for k in sizes)
        f = [(c & yes).bit_count() / c.bit_count() for c in cells]
        s = h * (f[0] - f[1] - f[2] + f[3])
        score = (s**2 / (1 + h) - math.log1p(h)) / 2
        if score > best + 1e-12:
            best, pair = score, (i, j)
    return best, pair


@pytest.mark.parametrize("p", [3, 17, 128, 129, 263])
def test_scan_against_scalar_search_across_bins_and_chunks(monkeypatch, p):
    rng = np.random.default_rng(6910 + p)
    x = rng.normal(size=(65, p))
    x[:, 0] = rng.integers(0, 5, size=len(x))
    y = rng.integers(0, 2, size=len(x)).astype(float)
    if p == 263:
        # The best pair starts beyond the first tile of 256 threshold masks.
        y = (
            (x[:, -2] < np.median(x[:, -2])) != (x[:, -1] < np.median(x[:, -1]))
        ).astype(float)
    expected, key = brute_scan(x, y)
    results = []
    inner = screen._candidate

    def observe(*args):
        results.append(inner(*args))
        return results[-1]

    monkeypatch.setattr(screen, "_candidate", observe)
    assert screen.scan(x, y) == key
    close(results[-1][0], expected)
    if p == 263:
        assert key == (261, 262) and len(results) == 2
        assert results[-1][0] > results[0][0]
    assert screen.scan(x, 1 - y, 42) == key


@pytest.mark.parametrize("last", [2, 3])
def test_aliases_constants_and_minimum_cell_support(last):
    a, b = np.repeat(list(product([0.0, 1.0], repeat=2)), [8, 8, 7, last], axis=0).T
    x = np.column_stack((a * 0, a, 1 - a, 5 + 2 * a, b, -b))
    y = (a != b).astype(float)
    np.testing.assert_array_equal(screen.representatives(x), [1, 4])
    np.testing.assert_array_equal(screen.representatives(x[::-1]), [1, 4])
    # Only genuinely binary aliases collapse, even if a real-valued cut matches.
    z = a + 0.1 * b
    np.testing.assert_array_equal(screen.representatives(np.c_[x, z, z]), [1, 4, 6, 7])
    for nominate in (screen.scan, screen.path):
        assert nominate(x, y, 31) == ((1, 4) if last == 3 else None)
        assert nominate(x[:, :4], y, 31) is None
        assert nominate(x[:, :1], y, 31) is None


def test_scan_tied_multilevel_partitions_use_first_pair():
    a, b = np.repeat(list(product(range(4), range(2))), 6, axis=0).T
    x = np.column_stack((a, b, 5 + a**2)).astype(float)
    y = ((a >= 2) != b).astype(float)
    assert screen.scan(x, y) == (0, 1)
    assert screen.scan(x[:, ::-1], y) == (0, 1)


@pytest.mark.parametrize("p", [8, 129])
def test_path_recomputes_supported_energy_in_original_coordinates(p):
    rng = np.random.default_rng(6902)
    x = rng.normal(size=(64, p))
    x[:, 0] = 4
    x[:, 1] = x[:, 1] > 0
    x[:, 2] = 1 - x[:, 1]
    keep = np.array([1, *range(3, p)])
    y = rng.integers(2, size=len(x)).astype(float)
    energy = defaultdict(float)
    excluded = 0
    for model in paths(x[:, keep], y, 79, "fresh", members=2):
        for t, (a, b, u, v) in enumerate(model.splits):
            if b < 0:
                continue
            i, j = keep[model.active[[a, b]]]
            row = (x[:, i] > model.cuts[a][u]).astype(int)
            row += 2 * (x[:, j] > model.cuts[b][v])
            if np.bincount(row, minlength=4).min() < 3:
                excluded += 1
                continue
            values = model.values[t, 1, row]
            if np.any(values):
                energy[tuple(sorted((i, j)))] += float(values @ values) / len(row)
    assert excluded and energy
    assert screen.path(x, y, 79) == min(energy, key=lambda k: (-energy[k], k))


def direct_direction(train, y, query, pair):
    """Average contrasts by explicit masks for features with at most eight levels."""
    cols = [np.unique(train[:, j]) for j in pair]
    assert max(map(len, cols)) <= 8
    cuts = [(v[:-1] + v[1:]) / 2 for v in cols]
    values, weights = [], []
    cells = np.array(list(product([False, True], repeat=2)))

    def memberships(rows, thresholds):
        high = rows[:, pair] > thresholds
        return (high[:, None, :] == cells[None, :, :]).all(axis=2)

    for thresholds in product(*cuts):
        mask = memberships(train, thresholds)
        sizes = mask.sum(axis=0)
        if sizes.min() < 3:
            continue
        contrast = np.array([1, -1, -1, 1]) / sizes
        contrast /= np.abs(contrast).mean()
        v = mask @ contrast
        prec = 1 + v @ v / 4
        slope = (v @ y) / prec
        weights.append(math.exp(0.5 * slope**2 * prec) / math.sqrt(prec))
        values.append(memberships(query, thresholds) @ contrast * slope)
    return np.average(values, axis=0, weights=weights)


@pytest.mark.parametrize("search", ["scan", "path"])
def test_heldout_scores_isolation_and_nomination_seeds(monkeypatch, search):
    x, y, folds, _ = xor()
    rng = np.random.default_rng(6915)
    # More than one supported cut, with a genuine effect at the middle one.
    signal = 2 * x[:, [2, 6]] + rng.integers(0, 2, size=(len(x), 2))
    x = np.column_stack((signal, rng.integers(0, 4, size=(len(x), 3))))
    cv = rng.normal(size=(len(y), 5))
    observe = Mock(wraps=getattr(screen, search))
    monkeypatch.setattr(screen, search, observe)
    decision = screen.assess(x, y, folds, 17, cv, search)
    assert decision.pair == (0, 1) and decision.support == 3
    assert [c.args[2] for c in observe.call_args_list] == [
        17 + i * 8192 for i in range(4)
    ]
    for i, (a, v) in enumerate(folds):
        xx, yy, _ = observe.call_args_list[i].args
        np.testing.assert_array_equal(xx, x[a])
        np.testing.assert_array_equal(yy, y[a])
        d = direct_direction(xx, yy, x[v], (0, 1))
        base = math.log((yy.sum() + 0.5) / ((1 - yy).sum() + 0.5))
        ref = base + 0.7 * cv[v, 1] + 0.3 * cv[v, 2]
        close(decision.radii[i], sum(d**2) / 4)
        close(decision.scores[i], sum(d * (y[v] - expit(ref))))
    np.testing.assert_array_equal(observe.call_args_list[-1].args[0], x)
    np.testing.assert_array_equal(observe.call_args_list[-1].args[1], y)
    a, v = folds[0]
    flipped = y.copy()
    flipped[v] = 1 - y[v]
    changed = screen.assess(x, flipped, folds, 17, cv, search)
    assert changed.proposed[0] == decision.proposed[0]
    assert changed.radii[0] == decision.radii[0]
    d = direct_direction(x[a], y[a], x[v], (0, 1))
    close(changed.scores[0] - decision.scores[0], d @ (flipped[v] - y[v]))
    assert changed.scores[0] < 0 < decision.scores[0]


@pytest.mark.parametrize("search", ["scan", "path"])
def test_full_estimator_heldout_labels_only_change_residuals_in_their_block(search):
    x, y, folds, _ = xor()
    before = ProbePairBoost(seed=17, search=search).fit(x, y, folds=folds).decision_
    for i, (a, v) in enumerate(folds):
        edited = y.copy()
        edited[v] = 1.0
        after = (
            ProbePairBoost(seed=17, search=search).fit(x, edited, folds=folds).decision_
        )
        assert before.proposed[i] == after.proposed[i] == (2, 6)
        assert before.radii[i] == after.radii[i]
        d = direct_direction(x[a], y[a], x[v], (2, 6))
        # This equality also tests isolation of the fitted Gate/kernel anchor.
        close(after.scores[i] - before.scores[i], d @ (edited[v] - y[v]))


def test_nominations_vary_by_fold_and_missing_direction_contributes_zero(monkeypatch):
    x, y, folds, _ = xor()
    x = (x > 0).astype(float)
    pair, other = (2, 6), (0, 3)
    keys = [pair, None, other, pair]
    monkeypatch.setattr(screen, "path", Mock(side_effect=keys))
    decision = screen.assess(x, y, folds, 17, np.zeros((len(y), 5)), "path")
    assert decision.pair == pair and decision.proposed == tuple(keys[:3])
    assert decision.support == 1
    assert decision.scores[1] == decision.radii[1] == 0
    for i in (0, 2):
        a, v = folds[i]
        d = direct_direction(x[a], y[a], x[v], keys[i])
        close(decision.scores[i], d @ (y[v] - 0.5))
        close(decision.radii[i], d @ d / 4)
    assert decision.radii[2] > 0
    assert decision.weight("stable") == 0 < decision.weight("soft")


def test_weight_boundaries_amplitude_clipping_and_leave_one_out():
    pair = (0, 2)

    def choose(scores, count=2):
        votes = (pair,) * count + (None,) * (3 - count)
        return screen.Decision(pair, votes, scores, (2.0, 1.0, 1.0))

    d = choose((3, 1, 1))
    assert d.weight("off") == 0
    assert d.weight("force") == d.weight("hard") == 1
    assert d.weight("soft") == d.weight("stable") == 3 / 8
    assert d.weight("robust") == d.weight("smooth") == 5 / 8
    assert choose((2, 0, 0)).weight("soft") == 0
    assert choose((np.nextafter(2.0, np.inf), 0, 0)).weight("soft") > 0
    assert choose((20, 1, 1)).weight("soft") == 1
    assert choose((-1, 0, 0)).weight("smooth") == 0
    for rule in ("robust", "hard"):
        assert choose((1, 1, 1)).weight(rule) == 0
        assert choose((5, 1, -1)).weight(rule) == 0
        assert choose((3, 1, 1), count=1).weight(rule) == 0
        assert choose((3, 1, 1), count=3).weight(rule) > 0
    with pytest.raises(ValueError):
        d.weight("unknown")
    none = screen.Decision(None, (None,) * 3, (20, 20, 20), (1, 1, 1))
    assert none.support == 0 and all(none.weight(rule) == 0 for rule in probe.RULES)


@pytest.mark.parametrize("search", ["scan", "path"])
def test_refit_counts_and_effective_logits(monkeypatch, search):
    x, y, folds, q = xor()
    base = BlendPairBoost(seed=17, policy="off").fit(x, y, folds=folds)
    expected = base.decision_function(q)
    direction = direct_direction(x, y, q, (2, 6))
    inner = Mock(wraps=screen.term)
    outer = Mock(wraps=probe.term)
    nominate = Mock(wraps=getattr(screen, search))
    monkeypatch.setattr(screen, "term", inner)
    monkeypatch.setattr(probe, "term", outer)
    monkeypatch.setattr(screen, search, nominate)
    weights = {}
    for rule in probe.RULES:
        for spy in (inner, outer, nominate):
            spy.reset_mock()
        model = ProbePairBoost(seed=17, rule=rule, search=search)
        assert model.fit(x, y, folds=iter(folds)) is model
        assert model.base_margin(q).tobytes() == expected.tobytes()
        assert model.decision_.pair == (None if rule == "off" else (2, 6))
        assert model.replay_ == (rule != "off")
        verify = rule not in {"off", "force"}
        assert inner.call_count == (3 if verify else 0)
        assert nominate.call_count == (4 if verify else int(rule == "force"))
        assert outer.call_count == int(rule != "off")
        if rule == "off":
            assert model.target_ is None
        else:
            xx, yy, pair = outer.call_args.args
            np.testing.assert_array_equal(xx, x)
            np.testing.assert_array_equal(yy, y)
            assert pair == (2, 6) == model.target_.pair
            close(model.target_.margin(q), direction)
            assert nominate.call_args.args[2] == 17 + 24576
        if verify:
            assert model.decision_.support == 3
            assert model.target_weight_ == model.decision_.weight(rule)
        else:
            assert model.decision_.scores == model.decision_.radii == ()
        weights[rule] = model.target_weight_
        z = expected + weights[rule] * direction
        close(model.decision_function(q), z)
        close(model.predict_proba(q), np.column_stack((expit(-z), expit(z))))
        np.testing.assert_array_equal(model.predict(q), z > 0)
    assert weights["off"] == 0 < weights["soft"] < weights["smooth"] <= 1
    assert weights["force"] == weights["hard"] == 1
    assert weights["stable"] == weights["soft"]
    assert weights["robust"] == weights["smooth"]


def test_zero_weight_does_not_trigger_extra_full_fit(monkeypatch):
    x, y, folds, q = xor()
    pair = (2, 6)
    refusal = screen.Decision(pair, (pair,) * 3, (0.5, 0.5, 1.0), (1, 1, 2))
    monkeypatch.setattr(probe, "assess", Mock(return_value=refusal))
    forbidden = Mock(side_effect=AssertionError("Unnecessary full-data refit"))
    monkeypatch.setattr(probe, "term", forbidden)
    model = ProbePairBoost(seed=17).fit(x, y, folds=folds)
    assert model.decision_.pair == pair and model.target_weight_ == 0
    assert model.target_ is None and not model.replay_
    np.testing.assert_array_equal(model.base_margin(q), model.decision_function(q))
    forbidden.assert_not_called()


def test_exact_blend_off_anchor_with_nonzero_linear_and_stump_weights():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(64, 7))
    y = (x[:, 1] > 0).astype(float)
    q = rng.normal(size=(19, 7))
    ref = BlendPairBoost(seed=17, policy="off").fit(x, y)
    _, linear, stump, _ = ref.predict_components(q).T
    assert np.ptp(linear) > 0.001 and np.ptp(stump) > 1 and ref.simple_weight_ > 0
    for rule in ("off", "soft", "force"):
        model = ProbePairBoost(seed=17, rule=rule).fit(x, y)
        assert model.simple_weight_ == ref.simple_weight_
        assert model.linear_weights_.tobytes() == ref.linear_weights_.tobytes()
        assert model.coef_.tobytes() == ref.coef_.tobytes()
        z = ref.decision_function(q)
        assert model.base_margin(q).tobytes() == z.tobytes()
        if rule == "off":
            assert model.decision_function(q).tobytes() == z.tobytes()
        if rule == "force":
            # The extra direction is added to the already mixed anchor.
            close(model.decision_function(q), z + model.target_.margin(q))


def test_sklearn_binary_classification_tag():
    assert not get_tags(ProbePairBoost()).classifier_tags.multi_class


def test_clone_input_immutability_and_fallback_clears_previous_fit():
    x, y, folds, q = xor()
    model = ProbePairBoost(seed=np.int64(17))
    assert model.get_params() == {"seed": 17, "search": "path", "rule": "soft"}
    assert is_classifier(model)
    with pytest.raises(NotFittedError):
        model.base_margin(q)
    original = x.copy(), y.copy(), q.copy()
    model.fit(x, y, folds=folds)
    expected = model.decision_function(q)
    assert model.replay_ and model.target_ is not None
    np.testing.assert_array_equal(model.classes_, [0, 1])
    assert model.n_features_in_ == x.shape[1]
    for a, b in zip(original, (x, y, q), strict=True):
        np.testing.assert_array_equal(a, b)
    other = clone(model)
    assert other.get_params() == model.get_params()
    with pytest.raises(NotFittedError):
        other.predict_proba(q)
    assert other.fit(x, y).decision_function(q).tobytes() == expected.tobytes()
    for positive in (0, 2, 94, 96):
        model.fit(x[:, :2], np.arange(len(y)) < positive)
        assert model.fallback_ and not model.replay_
        assert model.n_features_in_ == 2
        assert model.decision_ == screen.Decision(None, (), (), ())
        assert model.fitted_ is model.linear_ is model.stumps_ is model.target_ is None
        assert model.target_weight_ == model.simple_weight_ == model.rho_ == 0
        close(model.linear_weights_, 0.0)
        close(model.predict_proba(q[:, :2])[:, 1], (positive + 0.5) / (len(y) + 1))
        with pytest.raises(ValueError):
            model.predict(q)
    assert model.fit(x, y).decision_function(q).tobytes() == expected.tobytes()


@pytest.mark.parametrize("rule", ["force", "soft"])
def test_no_admissible_pair_with_nonconstant_labels(rule):
    x = np.ones((24, 4))
    x[:, 1] = np.arange(24) % 2
    x[:, 2] = 1 - x[:, 1]
    y = np.arange(24) % 3 == 0
    model = ProbePairBoost(rule=rule).fit(x, y)
    assert not model.fallback_ and not model.replay_
    assert model.decision_.pair is model.target_ is None
    assert model.target_weight_ == 0 and model.decision_.support == 0
    assert model.decision_.scores == (() if rule == "force" else (0.0,) * 3)
    np.testing.assert_array_equal(model.decision_function(x), model.base_margin(x))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"seed": -1},
        {"seed": True},
        {"seed": 0.5},
        {"rule": "auto"},
        {"rule": None},
        {"search": "greedy"},
        {"search": None},
    ],
)
def test_invalid_options(kwargs):
    x, y, _, _ = xor()
    with pytest.raises(ValueError):
        ProbePairBoost(**kwargs).fit(x, y)


def test_invalid_inputs_folds_and_queries():
    x, y, folds, q = xor()
    model = ProbePairBoost()
    for xx, yy in (
        (x[:8], y[:8]),
        (x[:, 0], y),
        (x[:, :0], y),
        (np.full_like(x, np.nan), y),
        (x, y[:-1]),
        (x, y[:, None]),
        (x, np.full_like(y, np.inf)),
        (x, y * 2),
    ):
        with pytest.raises(ValueError):
            model.fit(xx, yy)
    a, v = folds[0]
    bad_first = (a, np.r_[a[0], v[1:]])
    for bad in (folds[:2], [folds[0]] * 3, [bad_first, *folds[1:]]):
        with pytest.raises(ValueError):
            model.fit(x, y, folds=bad)
    with pytest.raises(ValueError, match="Both classes"):
        model.fit(x, np.isin(np.arange(len(y)), v), folds=folds)
    model.fit(x, y)
    for invalid in (q[:, 1:], q[:, 0], q[:0], np.full_like(q, np.nan)):
        with pytest.raises(ValueError):
            model.predict_proba(invalid)
