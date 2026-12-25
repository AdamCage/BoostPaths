"""Numerical, queue and prefix checks for the experimental binned booster."""
import numpy as np
import pytest

pytest.importorskip("numba")

from boostpaths.noise_tree import MODES, fit, prepare


def toy():
    rng = np.random.default_rng(907)
    x = rng.normal(size=(120, 6))
    y = (x[:, 0] + x[:, 1]*x[:, 2] + rng.normal(size=len(x)) > .2).astype(int)
    return prepare(x, rng.normal(size=(37, 6)), k=8), y


def test_training_only_quantiles_and_boundary_convention():
    x = np.column_stack((np.arange(8), np.ones(8)))
    query = np.array([[-1, -3], [1, 1], [1.01, 7], [5, 1], [20, 42]])
    data = prepare(x, query, k=4)
    np.testing.assert_array_equal(data.thresholds[0], [1, 3, 5])
    assert not len(data.thresholds[1])
    np.testing.assert_array_equal(data.train[:, 0], np.repeat(np.arange(4), 2))
    np.testing.assert_array_equal(data.query[:, 0], [0, 0, 1, 2, 3])
    assert not data.query[:, 1].any()
    assert data.train.dtype == data.query.dtype == np.uint8
    np.testing.assert_array_equal(prepare(x, x, k=4).train, data.train)


def test_first_stump_ordinary_unperturbed_weights_and_minima():
    x = np.arange(8.)[:, None]
    data = prepare(x, [[3.], [3.1]], 2)
    y = np.array([0, 0, 0, 1, 1, 1, 1, 1])
    p = 5/8
    g = np.array([4*p-1, 4*p-4])
    denom = 4*p*(1-p)+3.
    for mode in ("plain", "shared", "quadratic", "independent", "extra"):
        out = fit(data, y, mode, 11, (1,), min_data=4, min_hessian=denom-3., tau=90.)
        np.testing.assert_allclose(out.logits[:, 0], np.log(5/3)-.07*g/denom, atol=1e-14)
        np.testing.assert_allclose(out.q_selected, [np.sum(g*g)/denom])
        assert out.splits[0] == out.candidates[0] == out.admitted[0] == 1
        assert out.trees[0] == 1 and out.leaves[0] == 2
    for nmin, hmin in ((5, 0.), (4, denom-3.+1e-6)):
        out = fit(data, y, "plain", 11, (1,), min_data=nmin, min_hessian=hmin)
        assert out.trees[0] == 0
        np.testing.assert_allclose(out.logits, np.log(5/3))


def test_deletion_priorities_not_ordinary_queue_and_no_shrunken_gradients():
    # At the root only feature 0 has positive Q. For the two resulting
    # subtrees Q_left=0.35556 > Q_right=0.34632, but the worst-case gains
    # are 0.07030 and 0.14977, reversing the ordering even at half strength.
    groups = [(6, 5), (12, 6), (10, 3), (20, 10)]
    x = np.repeat([[0, 0], [0, 1], [1, 0], [1, 1]], [n for n, s in groups], axis=0)
    y = np.concatenate([np.arange(n) < s for n, s in groups])
    data = prepare(x, [[0, 0], [0, 1], [1, 0], [1, 1]])
    for mode in ("plain", "delete", "delete_half"):
        out = fit(data, y, mode, 3, (1,), leaves=3, min_data=5)
        assert out.splits[0] == 2 and out.leaves[0] == 3
        np.testing.assert_array_equal(out.feature_counts, [[1, 1]])
        assert out.changed[0] == 0
        assert out.queue_changed[0] == int(mode != "plain")
        if mode == "plain":
            expected = [2/4.5, 0., -2/10.5, -2/10.5]
        else:
            expected = [2/7.5, 2/7.5, -2/5.5, 0.]
            assert out.queue_q_best[0] > out.q_best[0]
        np.testing.assert_allclose(out.logits[:, 0], .07*np.array(expected), atol=1e-14)


def test_first_rejected_root_stops_all_later_prefixes():
    data = prepare([[0], [1]], [[0], [1]], 2)
    out = fit(data, [0, 1], "delete", 10, (1, 3, 5), min_data=1, min_hessian=0.)
    np.testing.assert_array_equal(out.rejected, [1, 1, 1])
    np.testing.assert_array_equal(out.scanned, [1, 1, 1])
    assert not out.trees.any() and not out.splits.any() and not out.logits.any()
    assert not out.feature_frequency.any() and not out.changed_fraction.any()
    half = fit(data, [0, 1], "delete_half", 10, (1,), min_data=1, min_hessian=0.)
    assert half.splits[0] == 1


def test_duplicate_candidates_count_as_changes_even_at_equal_gain():
    x = np.repeat([[0, 0], [1, 1]], 20, axis=0)
    data = prepare(x, [[0, 1], [1, 0]], 2)
    out = fit(data, x[:, 0], "uniform", 2, (1,))
    assert out.changed[0] == 1 and out.q_deficit[0] == 0.
    np.testing.assert_array_equal(out.feature_counts, [[0, 1]])
    for mode in ("plain", "shared", "quadratic"):
        stable = fit(data, x[:, 0], mode, 2, (1,))
        np.testing.assert_array_equal(stable.feature_counts, [[1, 0]])
        np.testing.assert_array_equal(stable.logits, -out.logits)


@pytest.mark.parametrize("mode", MODES)
def test_same_seed_reproduces_prefixes_and_local_bound(mode):
    data, y = toy()
    run = fit(data, y, mode, 0, (1, 4, 9), epsilon=.35, tau=.9)
    prefix = fit(data, y, mode, 0, (4,), epsilon=.35, tau=.9)
    np.testing.assert_array_equal(run.logits[:, 1], prefix.logits[:, 0])
    assert run.logits.shape == (37, 3)
    for name in ("trees", "leaves", "splits", "changed", "q_best", "q_selected", "admitted",
                 "candidates", "feature_counts", "queue_changed", "queue_q_best", "scanned", "rejected"):
        vals = getattr(run, name)
        np.testing.assert_array_equal(vals[1], getattr(prefix, name)[0])
        assert (np.diff(vals, axis=0) >= 0).all()
    np.testing.assert_array_equal(run.leaves, run.trees+run.splits)
    assert np.all(run.leaves <= 6*run.trees)
    assert np.all(run.splits <= run.admitted) and np.all(run.admitted <= run.candidates)
    np.testing.assert_allclose(run.feature_frequency.sum(axis=1), 1.)
    assert np.all(run.q_selected <= run.q_best) and np.all(run.q_best <= run.queue_q_best)
    if mode in ("plain", "shared", "uniform", "independent", "quadratic"):
        assert np.all(run.q_selected >= .65*run.queue_q_best - 1e-12)
        assert np.all(run.relative_q_deficit <= .35+1e-12)


def test_disabled_noise_and_fixed_training_independent_of_query():
    data, y = toy()
    plain = fit(data, y, "plain", 1, steps=(2, 3, 5))
    for mode in ("shared", "independent", "quadratic", "uniform"):
        for kwargs in ([dict(epsilon=0)] if mode == "uniform" else [dict(epsilon=0), dict(tau=0)]):
            off = fit(data, y, mode, 2**31-1, steps=plain.steps, **kwargs)
            np.testing.assert_array_equal(plain.logits, off.logits)
            np.testing.assert_array_equal(plain.feature_counts, off.feature_counts)
            assert not off.changed.any() and not off.queue_changed.any()
    rng = np.random.default_rng(128)
    x = rng.normal(size=(len(y), 3))
    a = fit(prepare(x, x[:8]), y, "shared", 23, steps=(2, 4))
    b = fit(prepare(x, np.vstack((x[:8], x*1e8))), y, "shared", 23, steps=(2, 4))
    np.testing.assert_array_equal(a.logits, b.logits[:8])
    np.testing.assert_array_equal(a.feature_counts, b.feature_counts)


@pytest.mark.parametrize("mode", ["shared", "quadratic"])
def test_common_row_draw_two_levels_against_direct_sums(mode):
    # Compute gains directly from row masks without histogram or kernel calls.
    # Two accepted splits require choosing the better of the two depth-one leaves.
    x = np.random.default_rng(124).normal(size=(80, 5))
    y = (np.arange(80) % 2).astype(float)
    data = prepare(x, x, k=8)
    g = .5-y
    tau = 1.3
    for seed in range(3):
        w = .5*np.random.default_rng(seed).standard_normal(len(y))

        def cost(mask, perturbed):
            dg = g[mask].sum()
            den = .25*mask.sum()+3.
            if not perturbed:
                return dg**2/den
            change = tau*w[mask].sum()
            if mode == "shared":
                return (dg**2 + 2*dg*change)/den
            return (dg+change)**2/den

        leaves = [np.ones(len(y), dtype=bool)]
        counts = np.zeros(x.shape[1], dtype=int)
        total_q = 0.
        for _ in range(2):
            options = []
            for i, mask in enumerate(leaves):
                choices = []
                for j, cuts in enumerate(data.thresholds):
                    for cut in cuts:
                        left = mask & (x[:, j] <= cut)
                        right = mask & ~left
                        if left.sum() < 5 or right.sum() < 5:
                            continue
                        q, score = [cost(left, t) + cost(right, t) - cost(mask, t) for t in (False, True)]
                        if q > 0.:
                            choices.append((q, score, i, j, left, right))
                if choices:
                    best = max(c[0] for c in choices)
                    options.append(max((c for c in choices if c[0] >= .2*best), key=lambda c: c[1]))
            q, _, i, j, left, right = max(options, key=lambda c: c[0])
            counts[j] += 1
            total_q += q
            leaves.pop(i)
            leaves.extend((left, right))
        pred = np.zeros(len(y))
        for mask in leaves:
            pred[mask] = -.07*g[mask].sum()/(.25*mask.sum()+3.)
        fitted = fit(data, y, mode, seed, (1,), leaves=3, depth=2, min_data=5, epsilon=.8, tau=tau)
        np.testing.assert_array_equal(fitted.feature_counts[0], counts)
        np.testing.assert_allclose(fitted.logits[:, 0], pred, rtol=0., atol=1e-14)
        assert fitted.q_selected[0] == pytest.approx(total_q)


def test_single_class_or_constant_features():
    x = np.ones((30, 2))
    data = prepare(x, x[:2])
    for y, p in ((np.zeros(30), .5/31), (np.ones(30), 30.5/31), (np.arange(30)<10, 1/3)):
        run = fit(data, y, "shared", 23, steps=(1, 3, 30))
        assert run.logits.shape == (2, 3)
        np.testing.assert_allclose(run.logits, np.log(p/(1-p)))
        assert not run.splits.any() and not run.leaves.any() and not run.trees.any()
        assert not run.relative_q_deficit.any() and not run.mean_admitted.any()


def test_validation():
    data, y = toy()
    for change in (dict(seed=-1), dict(seed=True), dict(seed=2**31), dict(steps=(3, 3)),
                   dict(steps=(3, 2)), dict(steps=()), dict(mode="bad"), dict(l2=-.1),
                   dict(min_hessian=-1.), dict(tau=np.nan), dict(eta=0.), dict(epsilon=1.1),
                   dict(leaves=1.5), dict(depth=0), dict(y=y+2)):
        with pytest.raises(ValueError):
            fit(data, **{**dict(y=y, mode="plain", seed=3), **change})
    for x, q, k in (([[0]], [[0]], 17), ([[np.inf]], [[0]], 2), ([[1]], [[1, 2]], 2)):
        with pytest.raises(ValueError):
            prepare(x, q, k)
