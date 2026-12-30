"""Inclusive exact conditional tails, symmetry and extreme log scores."""
from math import comb, isfinite, log
from random import Random

import numpy as np
import pytest
from scipy.stats import hypergeom

from research.guard209.tails import logp, weighted


def test_all_small_tables_against_exact_direct_sums():
    for n in range(19):
        for k in range(n+1):
            for r in range(n+1):
                support = range(max(0, k+r-n), min(k, r)+1)
                counts = [comb(k, x)*comb(n-k, r-x) for x in support]
                total = comb(n, r)
                for i, x in enumerate(support):
                    twice = 2*min(sum(counts[:i+1]), sum(counts[i:]))
                    expected = log(min(total, twice) / total)
                    assert logp(n, k, r, x) == pytest.approx(expected, abs=1.e-14, rel=0.)


def test_large_tables_against_scipy_both_inclusive_tails():
    rng = Random(209011)
    for n in (512, 2048, 8192):
        for i in range(32):
            k, r = rng.randrange(1, n), rng.randrange(1, n)
            lo, hi = max(0, k+r-n), min(k, r)
            x = rng.choice([lo, hi, rng.randint(lo, hi), k*r//n, (k*r+n-1)//n])
            dist = hypergeom(n, k, r)
            expected = min(0., log(2.) + min(dist.logcdf(x), dist.logsf(x-1)))
            got = logp(n, k, r, x)
            assert isfinite(got) and got <= 0.
            assert got == pytest.approx(expected, abs=6.e-10, rel=0.)
            assert got == logp(n, r, k, x)
            assert got == logp(n, n-k, r, r-x)
            assert got == logp(n, k, n-r, k-x)


def test_perfect_balanced_table_far_beyond_float_range():
    total = comb(8192, 4096)
    assert 2 / total == 0.
    expected = log(2.) - log(total)
    assert logp(8192, 4096, 4096, 4096) == expected
    assert logp(8192, 4096, 4096, 0) == expected
    # Second endpoint includes the perfect cell and the adjacent mass.
    near = log(2*(1 + 4096**2)) - log(total)
    assert logp(8192, 4096, 4096, 1) == pytest.approx(near, abs=1e-11, rel=0.)
    assert logp(8192, 4096, 4096, 2048) == 0.


def test_degenerate_counts_and_integer_types():
    for args in [(0, 0, 0, 0), (5, 0, 4, 0), (5, 3, 0, 0), (5, 5, 3, 3), (5, 4, 5, 4)]:
        assert logp(*args) == 0.
    assert logp(*(np.int64(v) for v in (10, 4, 5, 3))) == logp(10, 4, 5, 3)


def test_inconsistent_counts_and_boolean_aliases():
    for args in [(-1, 0, 0, 0), (3, 4, 2, 2), (3, 2, 4, 2), (3, -1, 2, 0),
                 (3, 2, -1, 0), (3, 2, 2, 0), (3, 2, 2, 3), (3, 1, 1, -1)]:
        with pytest.raises(ValueError):
            logp(*args)
    for i in range(4):
        for value in (True, np.bool_(True), 1., "1"):
            args = [1]*4
            args[i] = value
            with pytest.raises(ValueError):
                logp(*args)


def test_weighted_unclipped_and_invalid_inputs():
    assert weighted(0., 8, 4) == log(4 * 70 * 7**4) > 0.
    assert weighted(-301., 8, 1, 3) == -301. + log(4 * 8 * 3)
    for args in [(True, 8, 1), (float("nan"), 8, 1), (.1, 8, 4), (0., 8, 0), (0., 8, 9),
                 (0., 8, 1, 0), (0., True, 1), (0., 8, True), (0., 8, 1, 2.)]:
        with pytest.raises(ValueError):
            weighted(*args)
