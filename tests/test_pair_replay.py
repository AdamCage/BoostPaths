"""063b–d. Replay decisions against direct masks and weighted least squares."""

from itertools import combinations, product

import numpy as np
import pytest
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

from boostpaths.pair_kernel import central_cuts, guard_score
from boostpaths.pairboost import PairBoost, oof, paths, schedule

POLICIES = ("selective", "permuted", "guard", "median")


def sample(seed):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 4, (96, 5)).astype(float)
    y = (x[:, 0] > 1) ^ (x[:, 1] > 1) ^ (rng.random(len(x)) < 0.24)
    return x, y.astype(float)


def contrast(ids, y):
    """Independent label-space contrast. Scaling cancels from the ratio."""
    groups = [ids == k for k in range(4)]
    if not all(g.any() for g in groups):
        return 0.0
    w = sum(sign * g / g.sum() for sign, g in zip((1, -1, -1, 1), groups, strict=True))
    return (w @ (2 * y - 1)) ** 2 / (w @ w)


def test_guard_score_on_original_labels():
    rng = np.random.default_rng(17)
    ids = np.repeat(np.arange(4), [2, 5, 23, 8])
    rng.shuffle(ids)
    y = rng.integers(0, 2, size=len(ids)).astype(float)
    expected = contrast(ids, y)
    assert expected > 0
    for new_ids in (ids, ids ^ 1, ids ^ 2):
        for labels in (y, 1 - y):
            assert guard_score(new_ids, labels) == pytest.approx(expected)
    for k in range(4):
        assert guard_score(ids[ids != k], y[ids != k]) == 0


def test_central_cut_uses_empirical_mass_and_earliest_tie():
    x = np.array(
        [
            [0] * 4 + [1] * 4 + [2] * 4,
            [0] * 9 + [1, 2, 3],
            [0, 1, 2] + [3] * 9,
            [0] * 12,
        ],
        dtype=np.uint8,
    )
    np.testing.assert_array_equal(central_cuts(x, np.array([3, 4, 4, 1])), [0, 0, 2, 0])


def best_rule(x, g, h, proposals):
    """Exhaust all cuts directly on the raw four-level features."""
    candidates = [(-1, -1, 0, 0)]
    candidates.extend((a, -1, u, 0) for a, u in product(range(x.shape[1]), range(3)))
    for a, b in proposals:
        candidates.extend((a, b, u, v) for u, v in product(range(3), repeat=2))
    peak = -np.inf
    for a, b, u, v in candidates:
        ids = np.zeros(len(x), dtype=int)
        if a >= 0:
            ids += x[:, a] > u
        if b >= 0:
            ids += 2 * (x[:, b] > v)
        grad = np.bincount(ids, g, minlength=4)
        d = 1 + np.bincount(ids, h, minlength=4)
        value = grad @ (grad / d)
        if value > peak + 1e-12:
            peak = value
            winner = (a, b, u, v), ids, -grad / d, d
    return *winner, peak, len(candidates) - 1


def check_path(x, y, fitted, policy, member, forced=None):
    """Drive a complete reference trajectory independently of the fitted splits."""
    rounds, p = len(fitted.splits), x.shape[1]
    assert all(np.array_equal(np.unique(c), np.arange(4)) for c in x.T)
    edges, spare = schedule(p, rounds, [39, 63071, member])
    basis = np.array([[1, 0, 0], [1, 1, 0], [1, 0, 1], [1, 1, 1]])
    center = [
        min(range(3), key=lambda k: abs((col <= k).sum() - (col > k).sum()))
        for col in x.T
    ]
    tests = len(list(combinations(range(p), 2))) * (1 if policy == "median" else 9)
    threshold = 2 * np.log(40 * tests)
    z = np.full(len(y), np.log((y.sum() + 0.5) / ((1 - y).sum() + 0.5)))
    previous = None
    authorized = False
    for t, block in enumerate(edges):
        allow = authorized if forced is None else forced[t]
        proposals = list(map(tuple, block))
        replay = bool(allow and previous is not None and previous not in proposals)
        if t:
            proposals.append(previous if replay else tuple(spare[t]))
        prob = expit(z)
        rule, ids, w, d, gain, checks = best_rule(
            x, prob - y, prob * (1 - prob), proposals
        )
        a, b = rule[:2]
        np.testing.assert_array_equal(fitted.splits[t], rule)
        winner = (a, b) if b >= 0 else None
        same = winner is not None and winner == previous
        main = w
        if winner is not None:
            weights = np.sqrt(d)
            coef = np.linalg.lstsq(weights[:, None] * basis, weights * w, rcond=None)[0]
            main = basis @ coef
        interaction = w - main
        if policy == "median" and winner is not None:
            ids_ref = (x[:, a] > center[a]) + 2 * (x[:, b] > center[b])
            authorized = contrast(ids_ref, y) >= threshold
        elif policy == "guard":
            authorized = (same and authorized) or contrast(ids, y) >= threshold
        else:
            authorized = d @ interaction**2 > d @ main**2
        np.testing.assert_allclose(
            fitted.values[t], 0.2 * np.array([main, interaction]), atol=1e-12
        )
        z += 0.2 * w[ids]
        row = fitted.trace[t]
        np.testing.assert_array_equal(
            row[[1, 2, 5, 7, 8, 9]],
            [checks, len(proposals), same, authorized, allow, replay],
        )
        assert row[0] == pytest.approx(gain, abs=1e-11, rel=1e-12)
        assert row[3] == 0.2
        assert row[4] == pytest.approx(np.logaddexp(0, (1 - 2 * y) * z).mean())
        previous = winner
    np.testing.assert_allclose(fitted.predict_parts(x).sum(axis=1), z, atol=1e-12)


def test_selective_and_permuted_against_retrained_oracle():
    x, y = sample(17)
    settings = {"rounds": 39, "members": 2, "rate": 0.2}
    selected = paths(x, y, 39, "selective", **settings)
    controls = paths(x, y, 39, "permuted", **settings)
    for m, (fit, control) in enumerate(zip(selected, controls, strict=True)):
        check_path(x, y, fit, "selective", m)
        source = fit.trace[:, 8].astype(bool)
        rng = np.random.default_rng([39, 63317, m])
        expected = np.concatenate(
            [[False], *(rng.permutation(source[k : k + 16]) for k in (1, 17, 33))]
        )
        check_path(x, y, control, "permuted", m, forced=expected)
    original, control = selected[0], controls[0]
    assert np.any(original.splits != control.splits)
    assert np.any(original.trace[33:, 8] != control.trace[33:, 8])
    # Permitted after a stump, with no pair available to replay.
    assert control.splits[0, 1] == -1
    np.testing.assert_array_equal(control.trace[1, 8:], [1, 0])


def test_selective_requires_strict_dominance():
    x = np.repeat([[0, 0], [1, 0], [0, 1], [1, 1]], 4, axis=0).astype(float)
    y = np.array([0] * 4 + [1, 0] * 2 + [1] * 4 + [0, 1] * 2, dtype=float)
    fit = paths(x, y, 0, "selective", rounds=2, members=1)[0]
    assert fit.splits[0, 1] == 1
    np.testing.assert_array_equal(abs(fit.values[0, 0]), abs(fit.values[0, 1]))
    assert fit.trace[0, 7] == fit.trace[1, 8] == 0


@pytest.mark.parametrize("policy", ["guard", "median"])
def test_guarded_path_against_oracle(policy):
    x, y = sample(4)
    fit = paths(x, y, 39, policy, rounds=48, members=1, rate=0.2)[0]
    check_path(x, y, fit, policy, 0)
    if policy == "guard":
        # Crossing at step 15 persists through a weaker cut on the same pair.
        scores = []
        for a, b, u, v in fit.splits[15:18]:
            scores.append(contrast((x[:, a] > u) + 2 * (x[:, b] > v), y))
        assert scores[0] > 2 * np.log(40 * 90) > max(scores[1:])
        np.testing.assert_array_equal(fit.trace[15:18, 7], [1, 1, 0])
        np.testing.assert_array_equal(fit.trace[16:18, 5], [1, 0])
        assert fit.trace[18, 8] == 0


@pytest.mark.parametrize(
    "levels, repeats, expected", [((3, 4), 1, [0, 1]), ((4, 2), 3, [1, 0])]
)
def test_all_cut_multiplicity_vs_one_central_contrast(levels, repeats, expected):
    # First grid has Q=32/3 between the thresholds for one and six tests.
    # Second grid has Q=18 at the winner and Q=6 at the center.
    n, m = levels
    x = np.tile(list(product(range(n), range(m))), (repeats, 1)).astype(float)
    y = ((x[:, 0] > 0) ^ (x[:, 1] > (m - 1) / 2)).astype(float)
    x = np.column_stack([x, np.ones((len(x), 6))])
    for policy, decision in zip(("guard", "median"), expected, strict=True):
        fit = paths(x, y, 39, policy, rounds=2, members=1)[0]
        np.testing.assert_array_equal(fit.active, [0, 1])
        assert fit.trace[0, 7] == fit.trace[1, 8] == decision
        assert fit.trace[1, 9] == 0  # The only pair is already scheduled.


@pytest.mark.parametrize("policy", POLICIES)
def test_no_permissions_matches_fresh_exactly(policy):
    x = np.repeat(list(product(range(2), repeat=5)), 5, axis=0).astype(float)
    # Exactly additive class proportions. Pairs can still beat stumps.
    y = (np.arange(len(x)) % 5 < 1 + 2 * x[:, 0] + x[:, 1]).astype(float)
    fresh = paths(x, y, 73, "fresh", rounds=21, members=2)
    current = paths(x, y, 73, policy, rounds=21, members=2)
    for ref, fit in zip(fresh, current, strict=True):
        assert np.any(fit.splits[:, 1] >= 0)
        assert not fit.trace[:, 7:].any()
        np.testing.assert_array_equal(fit.splits, ref.splits)
        np.testing.assert_array_equal(fit.values, ref.values)
        np.testing.assert_array_equal(fit.trace[:, :7], ref.trace)


@pytest.mark.parametrize("policy", ["guard", "median"])
def test_family_counts_include_unscheduled_pairs(policy):
    # Every path includes a perfect checkerboard edge with Q=12. The six-column
    # family has 15 possible pairs, including the ten absent from the first path.
    x = np.repeat(list(product(range(2), repeat=2)), 3, axis=0).astype(float)
    y = (x[:, 0] != x[:, 1]).astype(float)
    assert 2 * np.log(40 * 5) < 12 < 2 * np.log(40 * 15)
    for copies in (1, 3):
        data = np.tile(x, (1, copies))
        fit = paths(data, y, 184, policy, rounds=2, members=1)[0]
        assert fit.splits[0, 1] >= 0
        assert fit.trace[0, 7] == fit.trace[1, 8] == (copies == 1)


@pytest.mark.parametrize("policy", POLICIES)
def test_without_eligible_pairs(policy):
    x = np.ones((16, 3))
    y = (np.arange(len(x)) % 2).astype(float)
    for column in (np.ones(len(x)), y):
        x[:, 1] = column
        fit = paths(x, y, 7, policy, rounds=5, members=1)[0]
        assert np.all(fit.splits[:, 1] == -1)
        assert not fit.trace[:, 7:].any()
        assert np.isfinite(fit.trace).all()


@pytest.mark.parametrize("policy", POLICIES)
def test_public_policy_and_fold_local_decisions(policy):
    x, y = sample(17)
    folds = list(StratifiedKFold(3, shuffle=True, random_state=5).split(x, y))
    settings = {"seed": 39, "policy": policy, "rounds": 22, "members": 1, "rate": 0.2}
    fit = PairBoost(mode="Pair", **settings).fit(x, y, folds=folds)
    assert fit.paths_[0].trace.shape == (22, 10)
    expected = oof(x, y, folds, anchor=False, **settings)
    test = folds[0][1]
    changed = y.copy()
    changed[test] = 1 - changed[test]
    check = oof(x, changed, folds, anchor=False, **settings)
    np.testing.assert_array_equal(expected[test], check[test])
