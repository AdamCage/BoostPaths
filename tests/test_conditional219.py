"""Independent tests for the conditional laws and structural controls in 219."""
from itertools import product
from math import comb
from statistics import NormalDist
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from research.conditional219 import run


CASES = ("visible", "silent", "axis")
SEEDS = tuple(range(219012, 219028))
COLS = np.array([3, 10, 7, 2, 0, 5])  # V=0 also tests ignored zero padding.


def law(x, case, cols):
    """Use parity of negative signs and conditional selection, without polynomial terms."""
    switches = cols[:1] if case == "axis" else cols[:4]
    positive = (np.count_nonzero(x[:, switches] <= 0., axis=1) % 2 == 0)
    branch = np.where(positive, x[:, cols[4]], x[:, cols[5]])
    main = 0. if case == "silent" else np.where(positive, 1.5, -1.5)
    return main + np.where(branch > 0., 1.4, -1.4)


def test_confirmatory_grid_excludes_the_pilot():
    assert run.SEEDS == SEEDS and 219011 not in run.SEEDS and run.CASES == CASES
    models = ("scaled", "axis_only", "catboost", "lightgbm", "xgboost",
              "aligned", "projected", "hybrid")
    assert run.MODELS == models
    expected = {(c, s, m) for s, c, m in product(SEEDS, CASES, models)}
    assert len(run.jobs()) == len(expected) == 384 and set(run.jobs()) == expected
    assert (run.ref.CAP, run.ref.ROWS, run.ref.REFS, run.ref.PAIRS) == (128, 32, 4, 8)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("seed", [SEEDS[0], SEEDS[-1]])
def test_generator_thresholds_independent_noise_and_target(case, seed):
    sample, cols, f = run.sample(case, seed)
    x, y, z, yt, tr, val, fields = sample
    assert x.shape == (5120, 24) and z.shape == (4096, 24)
    np.testing.assert_array_equal(tr, np.arange(4096))
    np.testing.assert_array_equal(val, np.arange(4096, 5120))
    np.testing.assert_array_equal(fields, np.arange(24))
    # Verify both label streams against an independently evaluated law.
    rng = np.random.default_rng([219, seed, CASES.index(case)])
    indices = rng.permutation(24)[:6]
    np.testing.assert_array_equal(cols, indices)
    expected = rng.standard_normal((9216, 24))
    offsets = [NormalDist().inv_cdf(q) for q in rng.uniform(.25, .75, 4)]
    expected[:, indices[:4]] -= offsets
    np.testing.assert_allclose(np.vstack((x, z)), expected, atol=2e-15, rtol=0.)
    logits = law(expected, case, indices)
    np.testing.assert_allclose(f, logits[len(x):], atol=1e-14, rtol=0.)
    labels = rng.random(len(expected)) < 1./(1.+np.exp(-logits))
    np.testing.assert_array_equal(np.r_[y, yt], labels)
    assert all(set(v) == {0, 1} for v in (y[tr], y[val], yt))


def _sign_cube():
    # The zero boundary is on the negative side of every sign.
    x = np.arange(64*24, dtype=float).reshape(64, 24)-730.
    x[:, COLS] = list(product((0., 2.), repeat=6))
    return x


@pytest.mark.parametrize("case", CASES)
def test_terms_on_all_sign_patterns_and_inactive_response(case):
    x = _sign_cube()
    f = law(x, case, COLS)
    terms = run.terms(case, COLS)
    actual = sum(coef*np.prod(2*(x[:, idx] > 0.)-1, axis=1) for coef, idx in terms)
    np.testing.assert_allclose(actual, f, atol=1e-14, rtol=0.)
    assert sorted(len(cols) for _, cols in terms) == {
        "visible": [1, 1, 4, 5, 5], "silent": [1, 1, 5, 5], "axis": [1, 1, 1, 2, 2]}[case]
    # Exactly one of V and W matters at each sign assignment.
    changes = []
    for j in COLS[4:]:
        flipped = x.copy()
        flipped[:, j] = 2.-x[:, j]
        alt = sum(coef*np.prod(2*(flipped[:, idx] > 0.)-1, axis=1) for coef, idx in terms)
        changes.append(abs(alt-actual))
    np.testing.assert_allclose(np.sort(changes, axis=0), np.tile([[0.], [2.8]], (1, 64)),
                               rtol=0., atol=1e-14)


def _all_coalitions(x, baseline, case, cols):
    """Brute force over 3 or 6 active fields. All other fields are dummy players."""
    active = cols[[0, 4, 5]] if case == "axis" else cols
    d = len(active)
    game = []
    for mask in range(1 << d):
        included = [int(c) for bit, c in enumerate(active) if mask & (1 << bit)]
        hybrid = np.broadcast_to(baseline, x.shape).copy()
        hybrid[:, included] = x[:, included]
        game.append(law(hybrid, case, cols))
    phi = np.zeros_like(x)
    for bit, col in enumerate(active):
        for mask in range(1 << d):
            if not (mask & (1 << bit)):
                marginal = game[mask | (1 << bit)]-game[mask]
                phi[:, col] += marginal/(d*comb(d-1, mask.bit_count()))
    return phi


@pytest.mark.parametrize("case", CASES)
def test_true_game_all_subsets_and_four_reference_average(case):
    data, cols, f = run.sample(case, SEEDS[1])
    refs, query = data[0][:4], data[2][:32]
    with patch.object(run.ref, "terms", run.terms):
        # Exhaust the six signs, including cases with a changed regime but no score change.
        cube = _sign_cube()
        for base in cube[[0, 9, 37, 63]]:
            np.testing.assert_allclose(run.ref.exact(cube, base, case, COLS),
                                       _all_coalitions(cube, base, case, COLS), atol=1e-13, rtol=0.)
        direct = np.mean([_all_coalitions(query, r, case, cols) for r in refs], axis=0)
        exact = np.mean([run.ref.exact(query, r, case, cols) for r in refs], axis=0)
        np.testing.assert_allclose(exact, direct, atol=1e-13, rtol=0.)
        np.testing.assert_allclose(exact.sum(axis=1)+law(refs, case, cols).mean(), f[:32],
                                   atol=1e-13, rtol=0.)

        class Oracle:
            def decision_function(self, x):
                return law(x, case, cols)

            def explain(self, x, reference):
                return law(reference[None], case, cols)[0], _all_coalitions(x, reference, case, cols)

        scores = run.ref.errors(Oracle(), case, cols, SEEDS[1], data[0], data[2], f, f, True)
        assert scores["exact"] < 1e-12 and scores["exact_off"] == 0.
        assert scores["off"] < 1e-12 and scores["zero"] > 0.
        # An oracle still incurs the finite permutation approximation error.
        assert scores["error"] == pytest.approx(scores["noise"], abs=1e-13)
        assert scores["error"] == pytest.approx(scores["approximation"], abs=1e-13)


def tree_at(*entries):
    """Breadth-first addresses for mixed radices, without routing any observations."""
    nodes = np.zeros((1+3+6+24, 5), dtype=np.int32)
    for level, address, node in entries:
        nodes[(0, 1, 4, 10)[level]+address, :len(node)] = node
    return SimpleNamespace(nodes=nodes, fanout=np.array([3, 2, 4, 2]))


REGIME = (4, 7, 2, 3, 10)  # intentionally permuted
OTHER = (1, 23)
V = (1, 0)
W_PAIR = (7, 21, 5)


@pytest.mark.parametrize("entries,expected", [
    ([], (0, 0, 0)),
    ([(0, 0, (4, 7, 2, 3, 9)), (1, 0, V)], (0, 0, 0)),  # wrong support
    ([(0, 0, (3, 7, 2, 3, 10)), (1, 1, V)], (0, 0, 0)),  # padding is ignored
    ([(3, 4, REGIME)], (1, 0, 0)),
    ([(0, 0, V), (1, 1, REGIME), (1, 2, W_PAIR)], (1, 0, 0)),  # ancestor and sibling
    # The regime at address 1 has children 2 and 3 and grandchildren 8 through 15.
    ([(1, 1, REGIME), (2, 1, V), (2, 4, W_PAIR), (3, 7, V), (3, 16, V)], (1, 0, 0)),
    ([(1, 1, REGIME), (2, 2, OTHER), (3, 16, W_PAIR)], (1, 1, 0)),
    ([(1, 1, REGIME), (2, 3, OTHER), (3, 15, W_PAIR)], (1, 1, 1)),
    ([(1, 1, REGIME), (3, 8, V)], (1, 1, 1)),  # idle address in between
    ([(0, 0, REGIME), (1, 1, REGIME), (2, 0, W_PAIR), (2, 2, V)], (1, 1, 1)),
])
def test_continuation_follows_descendant_addresses(entries, expected):
    assert run.continuation(tree_at(*entries), COLS) == expected


def _hooks():
    return (run.ref.terms, run.ref.sample, run.ref.estimator,
            run.trajectory.SHARED, run.trajectory.dictionary)


def test_axis_only_disables_composites_during_validation_and_refit(monkeypatch):
    # Exercise the actual six paths on a tiny synthetic version of the law, with
    # no external library training, no registry verification and no warm-up fits.
    for attr, value in dict(N=384, VALID=64, TEST=48, WIDTH=8, CAP=2).items():
        monkeypatch.setattr(run.ref, attr, value)
    monkeypatch.setattr(run, "warm", lambda _: None)
    monkeypatch.setattr(run.ref.lock, "warm", lambda _: None)
    hooks = _hooks()
    models, requests = [], []
    original_model, original_dictionary = run.model, run.dictionary

    def capture(name, seed, length):
        obj = original_model(name, seed, length)
        models.append(obj)
        return obj

    def check_dictionary(active, sizes, seed, geometry):
        assert geometry == "axis"
        assert all(r.fraction == 0. for r in run.trajectory.SHARED)
        assert run.ref.sample is run.sample and run.ref.terms is run.terms
        tests, masks, dims = original_dictionary(active, sizes, seed, geometry)
        assert len(tests) == len(active) and np.all(tests[:, 0] == 1)
        requests.append(tuple(seed))
        return tests, masks, dims

    def forbidden(*args, **kwargs):
        pytest.fail("axis_only consulted a multivariate proposal")

    monkeypatch.setattr(run, "model", capture)
    monkeypatch.setattr(run, "dictionary", check_dictionary)
    monkeypatch.setattr(run.trajectory, "screened", forbidden)
    monkeypatch.setattr(run.trajectory, "align", forbidden)
    row = run.fit(("visible", SEEDS[0], "axis_only"))
    assert all(a is b for a, b in zip(_hooks(), hooks, strict=True))
    model, = models
    assert row["model"] == "axis_only"
    assert row["joint"] == row["found"] == row["below"] == row["linked"] == 0
    assert len(requests) == 6*run.ref.CAP+sum(row["rounds"])
    active = [int(k) for _, _, _, trees in model.estimators_ for t in trees for k in t.nodes[:, 0] if k]
    assert set(active) == {1}
    assert [r.scale for r in model.recipes_] == [False, True, False, False, False, True]
    assert not model.aligned_counts_.any()
    assert row["excess"] >= -1e-12 and row["exact"] >= 0.


@pytest.mark.parametrize("method", ["axis_only", "scaled", "catboost"])
def test_scoped_patches_also_restore_on_failure(monkeypatch, method):
    hooks = _hooks()
    monkeypatch.setattr(run, "warm", lambda _: None)

    def fail(job):
        terms, sample, estimator, rules, dictionary = _hooks()
        assert terms is run.terms and sample is run.sample
        assert (estimator is hooks[2]) == (method == "catboost")
        assert job == ("silent", SEEDS[2], "catboost" if method == "catboost" else "shared")
        if method == "axis_only":
            assert dictionary is run.axis_dictionary and all(r.fraction == 0. for r in rules)
        else:
            assert rules is hooks[3] and dictionary is hooks[4]
        raise RuntimeError("expected interruption")

    monkeypatch.setattr(run.ref, "fit", fail)
    with pytest.raises(RuntimeError, match="expected interruption"):
        run.fit(("silent", SEEDS[2], method))
    assert all(a is b for a, b in zip(_hooks(), hooks, strict=True))


def test_axis_only_refuses_a_composite_even_if_unrelated_to_the_regime(monkeypatch):
    hooks = _hooks()
    monkeypatch.setattr(run, "warm", lambda _: None)

    def invalid_fit(job):
        obj = run.ref.estimator("shared")
        obj.estimators_ = [(0., None, None, [tree_at((0, 0, (2, 1, 2)))])]
        return {"case": job[0]}

    monkeypatch.setattr(run.ref, "fit", invalid_fit)
    with pytest.raises(ValueError, match="Composites in axis control"):
        run.fit(("axis", SEEDS[2], "axis_only"))
    assert all(a is b for a, b in zip(_hooks(), hooks, strict=True))
