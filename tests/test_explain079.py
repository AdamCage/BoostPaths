"""079. Attribution invariants independent of the public datasets."""

import numpy as np
import pytest

from research.explain079 import attribution as a


def fixture(name="synthetic", p=8):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(90, p))
    j = 0
    for size in a.WIDTHS.get(name, ()):
        if size > 1:
            x[:, j:j+size] = np.eye(size)[rng.integers(size, size=len(x))]
        j += size
    return x[:50], x[50:82]


@pytest.mark.parametrize("task", list(a.WIDTHS))
def test_unbroken_indicators_and_independent_reserve(task):
    widths = a.WIDTHS[task]
    train, sample = fixture(task, sum(widths))
    design = a.make_design(task, train, sample)
    assert len(set(np.r_[design.reserve, design.background])) == 8
    assert np.array_equal(design.orders, a.make_design(task, train, sample).orders)
    assert np.all(np.sort(design.orders, axis=-1) == np.arange(len(widths)))
    assert np.array_equal(design.orders[..., 0, :], design.orders[..., 1, ::-1])
    assert np.all(np.diff(np.sort(design.random, axis=-1), axis=-1) > 0)

    def score(x):
        assert len(x) <= a.BATCH
        for j, width in enumerate(widths):
            if width > 1:
                np.testing.assert_array_equal(x[:, design.groups == j].sum(axis=1), 1)
        return x.sum(axis=1)

    f, ref, halves = a.contributions(score, sample, train, design)
    np.testing.assert_allclose(halves.sum(axis=2) + ref.mean(),
                               np.repeat(f[:, None], 2, axis=1), atol=1e-12)
    a.deletion(score, f, sample, train, design, halves.mean(axis=1))
    first = np.flatnonzero(design.groups == np.argmax(widths))[0]
    train[0, first] = 2
    with pytest.raises(ValueError, match="indicator"):
        a.make_design(task, train, sample)


def test_antithetic_paths_exact_for_bilinear_and_linear_terms():
    train, sample = fixture(p=48)
    design = a.make_design("tiny", train, sample)
    counts = []

    def score(x):
        counts.append(len(x))
        return 2 + x[:, 1] + x[:, 0] * x[:, 2]

    f, b, halves = a.contributions(score, sample, train, design)
    assert max(counts) <= a.BATCH
    assert sum(counts) == 32 + 4 + 32 * 32 * 47
    expected = np.zeros_like(sample)
    for ref in train[design.background]:
        expected[:, 1] += sample[:, 1] - ref[1]
        for i, j in ((0, 2), (2, 0)):
            expected[:, i] += (sample[:, i] - ref[i]) * (sample[:, j] + ref[j]) / 2
    for block in (0, 1):
        np.testing.assert_allclose(halves[:, block], expected / 4, atol=1e-12)
    np.testing.assert_allclose(halves.mean(axis=1).sum(axis=1) + b.mean(), f, atol=1e-12)


def test_grouped_native_and_masking_control():
    train, sample = fixture("mammography", 11)
    d = a.make_design("mammography", train, sample)
    beta = np.arange(11, dtype=float)

    class Linear:
        def explain(self, x, reference):
            return reference @ beta, (x - reference) * beta

    f, _, halves = a.contributions(lambda x: x @ beta, sample, train, d)
    base, phi = a.builtin(Linear(), sample, train, d)
    np.testing.assert_allclose(phi, halves.mean(axis=1), atol=1e-12)
    np.testing.assert_allclose(phi.sum(axis=1) + base.mean(), f, atol=1e-12)
    changes = a.deletion(lambda x: x @ beta, f, sample, train, d, phi, phi)
    assert changes.shape == (32, 4, 18)
    np.testing.assert_array_equal(changes[:, :, 16], changes[:, :, 17])
    top = a.top3(phi)
    for j, indices in enumerate((d.random[0, 0], top[0])):
        x = sample[0].copy()
        remove = np.isin(d.groups, indices)
        x[remove] = train[d.reserve[0], remove]
        assert changes[0, 0, 16 * j] == pytest.approx(abs(f[0] - x @ beta))


def test_metrics_ties_and_missing_triples():
    a1 = np.array([[8., 1., 1., 0.], [1., 0., 0., 0.], [0., 0., 0., 0.]])
    a2 = np.array([[-8., 1., 0., 3.], [1., 2., 1., 0.], [0., 0., 0., 0.]])
    assert a.compactness(a1) == (0.375, 2)
    assert a.stability(a1, a2) == (2/3, 1/3, 1)
    changes = np.ones((3, 4, 17))
    changes[:, :, 0] = 0
    assert a.mask_scores(changes)[0] == pytest.approx(0.5 + 0.5/16)


def test_common_paths_against_brute_force_with_interactions():
    """Deliberately nonlinear, asymmetric, including a one-hot group."""
    train, sample = fixture("mammography", 11)
    sample = sample[:2]
    d = a.make_design("mammography", train, sample)

    def nonlinear(x):
        return np.tanh(x[:, 0] + x[:, 1] + x[:, 6] * x[:, 10]) - (x[:, 2] > 0.5)

    _, _, halves = a.contributions(nonlinear, sample, train, d)
    naive = np.zeros_like(halves)
    for (i, b, j, orient) in np.ndindex(*d.orders.shape[:-1]):
        x = train[d.background[b]].copy()
        f = nonlinear(x[None, :])[0]
        for field in d.orders[i, b, j, orient]:
            mask = d.groups == field
            x[mask] = sample[i, mask]
            updated = nonlinear(x[None, :])[0]
            naive[i, j // 2, field] += (updated - f) / 16
            f = updated
    np.testing.assert_allclose(halves, naive, atol=1e-12)


def test_paired_report_rejects_missing_or_inconsistent_records():
    from research.explain079.report import METHODS, SEEDS, tables

    rows = []
    for task in ("left", "right"):
        for method in METHODS:
            for seed in SEEDS:
                own = method in ("pulse", "trees")
                row = dict(task=task, seed=seed, model=method, data_hash=task, version="test",
                           n_train=80, width=5, groups=5, inner_hash=str(seed),
                           weights=[0.7, 0.3], rounds=[1, 2], base=np.zeros(4), f=np.full(32, 5),
                           halves=np.ones((32, 2, 5)), changes=np.zeros((32, 4, 18 if own else 17)),
                           fit_cpu=1, common_cpu=0, mask_cpu=0, fit_wall=1, common_wall=1, mask_wall=1)
                if own:
                    row.update(native_cpu=1, native_wall=1, native_base=np.zeros(4),
                               native=np.ones((32, 5)))
                rows.append(row)
    args = (["left", "right"], "test")
    frame, summary, effects = tables(rows, *args)
    assert len(frame) == 10 and len(summary) == 5 and len(effects) == 20
    assert np.all(summary["mask_win"] == 0.5) and np.all(effects["delta"] == 0)
    for changed in (rows[:-1], [*rows, rows[0]], [*rows[:-1], dict(rows[-1], data_hash="other")],
                    [*rows[:-1], dict(rows[-1], inner_hash="other")],
                    [*rows[:-1], dict(rows[-1], f=np.ones(32))]):
        with pytest.raises(ValueError):
            tables(changed, *args)


def test_exact_check_with_dummy_and_four_way_term():
    from research.explain079.retina import TERMS, exact_by_term

    def model(x):
        ans = np.zeros((len(x), len(TERMS)))
        ans[:, 0] = 4 + x[:, 0] + x[:, 2]
        ans[:, 1] = np.prod(x[:, [0, 1, 3, 4]], axis=1)
        return ans

    x = np.ones(5)
    ref = np.array([0., 0., 1., 0., 0.])
    exact = exact_by_term(model, x, ref)
    np.testing.assert_allclose(exact[:, 0], [1, 0, 0, 0, 0], atol=1e-14)
    np.testing.assert_allclose(exact[:, 1], [.25, .25, 0, .25, .25], atol=1e-14)
    np.testing.assert_array_equal(exact_by_term(model, x, x), 0)
    merged = exact_by_term(model, x, ref, np.array([0, 0, 1, 2, 2]))
    np.testing.assert_allclose(merged[:, 1], [.5, 0, .5], atol=1e-14)
