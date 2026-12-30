"""Independent finite games and synthetic journals for study 197. No training."""
from itertools import product
from math import factorial
from statistics import mean, stdev
from types import SimpleNamespace

import numpy as np
import pytest

from research.truth197 import run


CASES = ("five", "four", "shift", "additive", "null")
COLS = np.array([5, 1, 6, 0, 3])


def _law(x, case, cols):
    a, b, c, d, e = (2. * (x[:, cols] > (.45 if case == "shift" else 0.)) - 1.).T
    if case == "null":
        return np.zeros(len(x))
    if case == "additive":
        return .75 * (a + b + c + d)
    if case == "five":
        return a * b * c * d * (1.5 + 1.25 * e)
    return 1.5 * a * b * c * d


def _coalitions(fn, x, ref):
    """Sum actual marginal changes over every subset of the other players."""
    n, d = x.shape
    masks = np.arange(2**d)[:, None] & (1 << np.arange(d))
    mixed = np.where(masks[:, None, :] != 0, x, ref)
    values = fn(mixed.reshape(-1, d)).reshape(-1, n)
    result = np.zeros((n, d))
    for j in range(d):
        for s in range(2**d):
            if s & (1 << j):
                continue
            k = s.bit_count()
            weight = factorial(k) * factorial(d - 1 - k) / factorial(d)
            result[:, j] += weight * (values[s | (1 << j)] - values[s])
    return result


@pytest.mark.parametrize("case", CASES)
def test_exact_against_all_coalitions_with_dummies_and_ties(case):
    cut = .45 if case == "shift" else 0.
    x = np.array(list(product((cut, np.nextafter(cut, np.inf)), repeat=7)))
    fn = lambda v: _law(v, case, COLS)
    np.testing.assert_array_equal(run.truth(x, case, COLS), fn(x))
    for ref in (x[0], x[93], x[-1]):
        expected = _coalitions(fn, x, ref)
        actual = run.exact(x, ref, case, COLS)
        np.testing.assert_allclose(actual, expected, rtol=0., atol=3e-14)
        np.testing.assert_allclose(actual.sum(axis=1), fn(x) - fn(ref[None])[0], atol=1e-14)
        assert not np.any(actual[:, [2, 4]])


def test_overlapping_terms_even_and_odd_flips():
    ref = np.ones(7)
    x = np.ones((3, 7))
    x[0, COLS[:4]] = -1.
    x[1, COLS[[0, 1, 2, 4]]] = -1.
    x[2, COLS] = -1.
    phi = run.exact(x, ref, "five", COLS)
    np.testing.assert_array_equal(phi[:, COLS], [
        [0., 0., 0., 0., 0.],
        [-1., -1., -1., 0., 0.],
        [-.5, -.5, -.5, -.5, -.5],
    ])
    with pytest.raises(ValueError):
        run.truth(x, "missing", COLS)


def test_reproducibility_and_shared_draws_across_laws():
    assert run.CASES == CASES and run.SEEDS == tuple(range(197011, 197027))
    assert (run.WIDTH, run.N, run.VALID, run.TEST) == (24, 5120, 1024, 4096)
    seed = 197014
    rng = np.random.default_rng(seed)
    fields = rng.permutation(24)[:5]
    x = rng.normal(size=(9216, 24))
    uniforms = rng.random(len(x))
    for case in CASES:
        f = _law(x, case, fields)
        labels = (uniforms < 1 / (1 + np.exp(-f))).astype(int)
        data, cols, oracle = run.sample(case, seed)
        np.testing.assert_array_equal(cols, fields)
        np.testing.assert_array_equal(oracle, f[5120:])
        expected = (x[:5120], labels[:5120], x[5120:], labels[5120:],
                    np.arange(4096), np.arange(4096, 5120), np.arange(24))
        for a, b in zip(data, expected, strict=True):
            np.testing.assert_array_equal(a, b)
    again = run.sample("five", seed)
    np.testing.assert_array_equal(again[0][0], x[:5120])
    assert not np.array_equal(run.sample("five", seed + 1)[0][0], x[:5120])


def _example():
    x = np.arange(1., 21.).reshape(4, 5)
    refs = -np.arange(1., 16.).reshape(3, 5)
    return x, refs, *run.design(x, refs, 197020)


def test_design_adds_one_field_in_each_step_and_reverses_each_order():
    x, refs, grid, rank = _example()
    assert (run.ROWS, run.REFS, run.PAIRS) == (32, 4, 8)
    assert rank.shape == (3, 16, 5) and grid.flags.c_contiguous
    np.testing.assert_array_equal(rank[:, :8] + rank[:, 8:], 4)
    np.testing.assert_array_equal(np.sort(rank, axis=2), np.broadcast_to(np.arange(5), rank.shape))
    paths = grid.reshape(3, 16, 4, 6, 5)
    for i, ref in enumerate(refs):
        for j, ranks in enumerate(rank[i]):
            expected = np.tile(ref, (4, 1))
            np.testing.assert_array_equal(paths[i, j, :, 0], expected)
            for k, field in enumerate(np.argsort(ranks), 1):
                expected[:, field] = x[:, field]
                np.testing.assert_array_equal(paths[i, j, :, k], expected)
    same, same_rank = run.design(x, refs, 197020)
    np.testing.assert_array_equal(same_rank, rank)
    np.testing.assert_array_equal(same, grid)
    assert not np.array_equal(run.design(x, refs, 197021)[1], rank)


def test_permutation_affine_multiple_references():
    x, refs, grid, rank = _example()
    beta = np.array([1., 2., -2., 0., .5])
    predict = lambda v: 19. + v @ beta
    got = run.permutation(predict, grid, rank, predict(x), predict(refs))
    np.testing.assert_allclose(got, (x - refs.mean(axis=0)) * beta, atol=1e-13)


def test_antithetic_permutations_exact_for_a_pair():
    x, refs, grid, rank = _example()
    predict = lambda v: v[:, 1] * v[:, 4] - 3. * v[:, 0]
    got = run.permutation(predict, grid, rank, predict(x), predict(refs))
    expected = np.mean([_coalitions(predict, x, ref) for ref in refs], axis=0)
    np.testing.assert_allclose(got, expected, rtol=0., atol=1e-12)


def test_higher_order_permutation_matches_individual_traversals():
    x, refs, grid, rank = _example()
    predict = lambda v: v[:, 3] * v[:, 4] * v[:, 2] + v[:, 0]
    got = run.permutation(predict, grid, rank, predict(x), predict(refs))
    expected = np.zeros_like(x)
    for i, ref in enumerate(refs):
        for ranks in rank[i]:
            a = np.tile(ref, (len(x), 1))
            for col in np.argsort(ranks):
                prev = predict(a)
                a[:, col] = x[:, col]
                expected[:, col] += predict(a) - prev
    np.testing.assert_allclose(got, expected / (len(refs) * 16), atol=1e-12)
    full = np.mean([_coalitions(predict, x, ref) for ref in refs], axis=0)
    assert not np.allclose(got, full)


def test_permutation_checks_each_endpoint():
    x, refs, grid, rank = _example()
    predict = lambda v: v.sum(axis=1)
    for wrong_base in (False, True):
        base, values = predict(refs), predict(x)
        (base if wrong_base else values)[1] += .01
        with pytest.raises(AssertionError):
            run.permutation(predict, grid, rank, values, base)


def test_error_components_with_known_irrelevant_term_and_exact_oracle():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(8, 24))
    z = rng.normal(size=(47, 24))
    expected = _law(z, "five", COLS)
    bad = 20

    def predict(v):
        return _law(v, "five", COLS) + 2. * v[:, bad]

    def explain(v, reference):
        result = np.zeros_like(v)
        result[:, COLS] = _coalitions(
            lambda a: _law(a, "five", np.arange(5)), v[:, COLS], reference[COLS])
        result[:, bad] = 2. * (v[:, bad] - reference[bad])
        return predict(reference[None])[0], result

    args = ("five", COLS, 197019, x, z, predict(z), expected)
    own = run.errors(SimpleNamespace(decision_function=predict, explain=explain), *args, True)
    shared = run.errors(SimpleNamespace(decision_function=predict), *args, False)
    assert {k: own[k] for k in shared} == shared
    off = 2. * np.abs(z[:32, bad] - x[:4, bad].mean()).mean()
    for key in ("off", "exact", "exact_off"):
        assert own[key] == pytest.approx(off, abs=1e-12)
    assert own["noise"] > 0.
    assert own["approximation"] == pytest.approx(own["noise"], abs=1e-12)
    assert own["error"] == pytest.approx(off + own["noise"], abs=1e-12)


def _records():
    rows = []
    for case, seed, name in run.jobs():
        j = seed - 197011
        diff = (j - 7) * .001 if name == "shared" else 0.
        stages = ["search"] * 6 + ["refit"] * 6 if name == "catboost" else []
        rows.append(dict(case=case, seed=seed, model=name, game=f"a{j}", data=f"b{j}",
                         noise=.01, zero=1., bayes=.45, rounds=[10]*6, stages=stages,
                         risk=.5+diff, excess=.05+diff, error=1.-2.*diff))
    return rows


def test_paired_intervals_use_sixteen_seeds_and_eight_comparisons():
    rows = _records()
    assert len(rows) == 400
    effects = run.tables(rows)["effects"]
    assert len(effects) == 40
    primary = effects[effects.case == "five"]
    assert len(primary) == 8
    for row in primary.itertuples():
        d = [(i - 7) * (.001 if row.metric == "risk" else -.002) for i in range(16)]
        half = 3.1771042997286782 * stdev(d) / 4  # t(15) quantile at 1 - 0.025/8
        np.testing.assert_allclose([row.delta, row.low, row.high],
                                   [mean(d), mean(d)-half, mean(d)+half], atol=1e-13, rtol=0.)
        assert row.wins == sum(v < 0 for v in d)
        assert row.losses == sum(v > 0 for v in d)


def test_journal_rejects_mismatched_cases_games_and_stages():
    for field, value in (("case", "null"), ("game", "other"), ("bayes", .3),
                         ("rounds", [129]*6), ("excess", -.01), ("stages", [])):
        records = _records()
        row = next(r for r in records if r["model"] == "catboost")
        row[field] = value
        with pytest.raises(ValueError):
            run.tables(records)
