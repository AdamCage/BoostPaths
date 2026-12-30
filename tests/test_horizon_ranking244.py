"""Exact all-contrast checks for the finite signed top-k certificate."""
from fractions import Fraction as F
from itertools import combinations, product
from random import Random
from unittest.mock import patch

import numpy as np
import pytest

from boostpaths.horizon_paths import ReferencePanel, margin_radius
from boostpaths.horizon_paths.ranking import Ranking, signed_radius, verify_ranking


def _contrasts(phi, m, k, slack):
    columns = list(zip(*phi))
    totals = [sum(map(F, col[:m])) for col in columns]
    order = sorted(range(len(columns)), key=lambda i: -abs(totals[i]))
    for i, j, eta in product(order[:k], order[k:], (-1, 1)):
        sign = 1 if totals[i] >= 0 else -1
        yield (i, j, eta), [sign*F(x) - eta*F(y) - F(slack)
                            for x, y in zip(columns[i], columns[j])]


def _check_bound(h, base, m, lam, radius):
    """Uncalibrated minima at j/m from all uniform panels, no greedy solver."""
    center = sum(map(F, base[:m])) / m
    w = [v + lam*(F(b)-center) for v, b in zip(h, base)]
    best = {}
    for ids in combinations(range(len(base)), m):
        j = sum(i >= m for i in ids)
        loss = sum(w[i] for i in ids) / m
        best[j] = min(best.get(j, loss), loss)
    if radius is None:
        assert min(best.values()) > 0
    else:
        # A fractional final swap interpolates adjacent levels.
        for j, value in best.items():
            if F(j, m) < radius:
                assert value > 0
        whole = int(m*radius)
        rem = m*radius - whole
        at_radius = (1-rem)*best[whole]
        if rem:
            at_radius += rem*best[whole+1]
        assert at_radius >= 0


def _check_screening(phi, base, m, contrasts, seen, radius):
    """Direct donor-to-reserve changes with and without a secant adjustment."""
    b = list(map(F, base))
    lo, hi = b.index(min(b)), b.index(max(b))
    limit = radius if radius is not None else F(min(m, len(b)-m), m)
    rates = {}
    for j, column in enumerate(zip(*phi)):
        x = list(map(F, column))
        secant = (x[hi]-x[lo])/(b[hi]-b[lo]) if b[hi] != b[lo] else 0
        for s in (-1, 1):
            rates[j, s] = min(
                max(s*(x[u]-x[v]-a*(b[u]-b[v]))
                    for u, v in product(range(m), range(m, len(b))))
                for a in (0, secant)
            )
    for key in contrasts.keys() - seen:
        i, j, eta = key
        sign = 1 if sum(F(row[i]) for row in phi[:m]) >= 0 else -1
        speed = max(0, rates[i, sign]+rates[j, -eta])
        assert sum(contrasts[key][:m])/m > limit*speed


def _all_pairs(phi, base, m, k, slack=0, seed=0):
    contrasts = dict(_contrasts(phi, m, k, slack))
    values = {key: margin_radius(h, base, m, seed=seed+1).radius
              for key, h in contrasts.items()}
    expected = min((v for v in values.values() if v is not None), default=None)
    ans = signed_radius(phi, base, m, k=k, slack=slack, seed=seed)
    assert isinstance(ans, Ranking)
    assert ans.radius == expected
    assert verify_ranking(ans, phi, base, m, k=k, slack=slack) is True
    assert isinstance(ans.bounds, tuple)
    seen = set()
    for i, j, eta, lam in ans.bounds:
        key = (i, j, eta)
        assert key in contrasts and key not in seen and isinstance(lam, F)
        seen.add(key)
        _check_bound(contrasts[key], base, m, lam, expected)
    if expected != 0:
        _check_screening(phi, base, m, contrasts, seen, expected)
    if expected is None:
        assert ans.weights is None and ans.critical is None
        return ans
    assert isinstance(ans.radius, F) and values[ans.critical] == expected
    q = ans.weights
    assert isinstance(q, tuple) and len(q) == len(base)
    assert all(isinstance(v, F) and 0 <= v <= F(1, m) for v in q)
    assert sum(q) == 1 and sum(q[m:]) == expected
    assert sum(v*F(b) for v, b in zip(q, base)) == sum(map(F, base[:m]))/m
    gap = sum(v*h for v, h in zip(q, contrasts[ans.critical]))
    if expected == 0:
        assert gap <= 0 and ans.bounds == ()
    else:
        assert gap == 0
    return ans


@pytest.mark.parametrize("n,m,d,k", [(3, 1, 2, 1), (4, 3, 5, 4), (6, 2, 6, 3),
                                     (7, 4, 4, 2), (8, 4, 8, 3)])
def test_all_signed_contrasts_rational_tables(n, m, d, k):
    rng = Random(244*n + k)
    for trial in range(10):
        phi = [[F(rng.randrange(-14, 15), rng.randrange(1, 8)) for _ in range(d)]
               for _ in range(n)]
        base = [F(rng.randrange(-2, 3), 3) for _ in range(n)] if trial else [1]*n
        _all_pairs(phi, base, m, k, F(trial % 3, 13), seed=trial)


@pytest.mark.parametrize("m,k", [(1, 1), (2, 2), (3, 3), (4, 1), (5, 4)])
def test_numeric_geometry_agrees_on_dyadic_examples(m, k):
    rng = np.random.default_rng(m*244 + k)
    for trial in range(4):
        base = rng.integers(-2, 3, size=6).astype(float)
        phi = rng.integers(-20, 21, size=(6, 5))/8.
        slack = trial / 64.
        exact = _all_pairs(phi, base, m, k, slack)
        hit = ReferencePanel(base, m).boundary(phi, k=k, slack=slack)
        if exact.radius is None:
            assert hit.distance == np.inf
        else:
            assert hit.distance == pytest.approx(float(exact.radius), abs=1e-10, rel=0.)


def test_ties_zero_tolerance_boundary_and_reversed_challenger():
    base = [0]*4
    assert _all_pairs([[1, -1]]*4, base, 2, 1).radius == 0
    assert _all_pairs([[0, 0, 0]]*4, base, 2, 2).radius == 0
    assert _all_pairs([[2, 1]]*4, base, 2, 1, 1).radius == 0
    # The initially positive outsider becomes a negative challenger.
    phi = [[-5, 1]]*2 + [[-5, -7]]*2
    ans = _all_pairs(phi, base, 2, 1)
    assert ans.radius == F(3, 4) and ans.critical == (0, 1, -1)
    assert _all_pairs(phi, base, 2, 1, F(1, 3)).radius == F(17, 24)


def test_rounding_the_original_means_would_lose_the_initial_ranking():
    eps = 2.**-52
    phi = [[1.+eps, 1.], [1., 1.], [1.-eps, 1.], [1.-eps, 1.]]
    assert np.mean(phi[:2], axis=0).tolist() == [1., 1.]
    assert _all_pairs(phi, [0]*4, 2, 1).radius == F(1, 4)
    tiny = F(1, 10**80)
    phi = [[1+tiny, 1]]*2 + [[1-tiny, 1]]*2
    assert _all_pairs(phi, [0]*4, 2, 1, tiny/3).radius == F(1, 3)


def _active_pair(copies=1):
    # Calibration forces reserve masses 2t/3 and t/3, so gap = 1 - 10t/3.
    b = [0, 0, -1, 2]
    h = [1, 1, -1, -5]
    phi = [[F(10-x+v, 2), F(10-x-v, 2)] for x, v in zip(b, h)]
    return ([line for line in phi for _ in range(copies)],
            [x for x in b for _ in range(copies)])


def test_safe_zero_fields_are_skipped_and_infinity_can_have_no_bounds():
    phi, base = _active_pair()
    phi = [row + [0]*16 for row in phi]
    ans = _all_pairs(phi, base, 2, 1)
    assert ans.radius == F(3, 10) and ans.critical == (0, 1, 1)
    assert ans.bounds and all(j == 1 for _, j, _, _ in ans.bounds)
    safe = _all_pairs([[4, -3, 2, 0, 0]]*4, base, 2, 3)
    assert safe.radius is None and safe.bounds == ()


def test_scale_128_references_with_one_active_pair_and_many_noise_fields():
    phi, base = _active_pair(32)
    noise = [F((-1)**i*(i % 3), 8) for i in range(96)]
    phi = [[12, -11, *row, *noise] for row in phi]
    ans = signed_radius(phi, base, 64, seed=244)
    assert ans.radius == F(3, 10)
    assert ans.critical == (2, 3, 1)
    assert sum(ans.weights[64:96]) == F(1, 5)
    assert sum(ans.weights[96:]) == F(1, 10)
    assert 0 < len(ans.bounds) < 2*3*(len(phi[0])-3)
    assert verify_ranking(ans, phi, base, 64) is True


def test_duplicate_challenger_at_equal_radius_requires_its_own_bound():
    phi, base = _active_pair()
    phi = [[x, y, -y, 0] for x, y in phi]
    ans = _all_pairs(phi, base, 2, 1)
    assert ans.radius == F(3, 10)
    keys = {entry[:3] for entry in ans.bounds}
    assert {(0, 1, 1), (0, 2, -1)} <= keys
    retained = tuple(entry for entry in ans.bounds if entry[:3] == ans.critical)
    incomplete = Ranking(ans.radius, ans.weights, ans.critical, retained)
    with pytest.raises(ValueError):
        verify_ranking(incomplete, phi, base, 2, k=1)


def test_infinite_requires_valid_bound_when_calibration_excludes_every_swap():
    phi, base = [[3, 1], [3, 1], [1, 4]], [0, 1, 1]
    ans = _all_pairs(phi, base, 1, 1)
    assert ans.radius is None and ans.bounds
    for bad in (Ranking(None, None, None, ()),
                Ranking(None, None, None, ((0, 1, 1, F(0)),)),
                Ranking(None, (F(1), F(0), F(0)), None, ans.bounds)):
        with pytest.raises(ValueError):
            verify_ranking(bad, phi, base, 1, k=1)


def test_verification_without_new_search_rejects_bad_witnesses_and_bounds():
    phi, base = _active_pair()
    ans = signed_radius(phi, base, 2, k=1)
    r, q, key, bounds = ans.radius, ans.weights, ans.critical, ans.bounds
    assert r == F(3, 10) and key == (0, 1, 1)
    # A heavier transfer still fails the display but is not a first failure.
    later = (F(1, 2), F(1, 20), F(3, 10), F(3, 20))
    uncalibrated = (F(1, 2), F(1, 5), F(0), F(3, 10))
    over_cap = (F(7, 10), F(0), F(1, 5), F(1, 10))
    invalid = [
        Ranking(F(9, 20), later, key, bounds),
        Ranking(r, uncalibrated, key, bounds),
        Ranking(r, over_cap, key, bounds),
        Ranking(F(1, 4), q, key, bounds),
        Ranking(float(r), q, key, bounds),
        Ranking(r, q[:-1], key, bounds),
        Ranking(r, q, (0, 1, -1), bounds),
        Ranking(r, q, (1, 0, 1), bounds),
        Ranking(r, q, key, bounds + bounds),
        Ranking(r, q, key, ()),
        Ranking(r, q, key, ((*key, F(0)),)),
        Ranking(r, q, key, ((*key, 1.0),)),
        Ranking(r, q, key, ((0, 1, True, F(4, 3)),)),
        Ranking(None, None, None, bounds),
    ]
    with patch("boostpaths.horizon_paths.ranking.margin_radius", side_effect=AssertionError), \
            patch("boostpaths.horizon_paths.ranking.signed_radius", side_effect=AssertionError):
        assert verify_ranking(ans, phi, base, 2, k=1) is True
        for bad in invalid:
            with pytest.raises(ValueError):
                verify_ranking(bad, phi, base, 2, k=1)
        with pytest.raises(ValueError):
            verify_ranking(ans, phi, base, 2, k=1, slack=F(1, 7))


def test_no_lower_bounds_allowed_on_initial_failure():
    phi = [[2, 2], [3, -1]]
    ans = signed_radius(phi, [0, 1], 1, k=1)
    assert ans.radius == 0 and not ans.bounds
    bad = Ranking(ans.radius, ans.weights, ans.critical, ((*ans.critical, F(0)),))
    with pytest.raises(ValueError):
        verify_ranking(bad, phi, [0, 1], 1, k=1)


@pytest.mark.parametrize("phi,base,m,k,slack", [
    ([[1, 2], [1]], [0, 1], 1, 1, 0),
    ([[1, 2]]*2, [0], 1, 1, 0),
    ([[1, 2]]*2, [0, 1], True, 1, 0),
    ([[1, 2]]*2, [0, 1], 2, 1, 0),
    ([[1, 2]]*2, [0, 1], 1, 2, 0),
    ([[1, 2]]*2, [0, 1], 1, 1, -1),
    ([[1, 2]]*2, [0, np.inf], 1, 1, 0),
    ([[1, np.nan]]*2, [0, 1], 1, 1, 0),
])
def test_invalid_ranking_inputs(phi, base, m, k, slack):
    with pytest.raises(ValueError):
        signed_radius(phi, base, m, k=k, slack=slack)
