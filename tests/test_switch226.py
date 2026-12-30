"""Independent arithmetic for the three possible Newton updates on the sign cube."""
from itertools import product
from math import fsum

import numpy as np
import pytest

from boostpaths.step_switch.candidates import alternatives, cells


# Lexicographic order gives addresses 4*[a>0]+2*[b>0]+[u>0].
CUBE = tuple(product((-1., 1.), repeat=3))


def test_cell_order_and_invalid_arguments():
    a, b, u = np.asarray(CUBE).T
    np.testing.assert_array_equal(cells(a, b, u), np.arange(8))
    args = [np.zeros(8), np.full(8, .25), a, b, u]
    with pytest.raises(ValueError):
        alternatives(*(v[:0] for v in args))
    with pytest.raises(ValueError):
        alternatives(*(v[:, None] for v in args))
    for i, v in enumerate(args):
        bad = args.copy()
        bad[i] = v[:-1]
        with pytest.raises(ValueError):
            alternatives(*bad)
        for value in (np.nan, np.inf, *((0., -2.) if i else ())):
            bad[i] = v.copy()
            bad[i][0] = value
            with pytest.raises(ValueError):
                alternatives(*bad)


def oracle(g, h, a, b, u):
    """Direct partitions and scalar sums, including unobserved addresses."""
    data = list(zip(a, b, u, strict=True))

    def leaf(key):
        answer = []
        for corner in CUBE:
            ids = [i for i, row in enumerate(data) if key(row) == key(corner)]
            answer.append(fsum(g[i] for i in ids) / (4. + fsum(h[i] for i in ids)))
        return answer

    def weight(row):
        x, y, z = row
        if x == y:
            return 0.
        ids = [i for i, (aa, bb, _) in enumerate(data) if (aa, bb) == (x, y)]
        if not ids:
            return 0.
        # z minus the mean is twice z times the mass of its opposite sign.
        return 2*x*z*fsum(h[i] for i in ids if u[i] == -z) / fsum(h[i] for i in ids)

    w = list(map(weight, data))
    beta = fsum(g[i]*v for i, v in enumerate(w)) / (4. + fsum(h[i]*v*v for i, v in enumerate(w)))
    raw = dict(pair=leaf(lambda t: t[:2]),
               switch=leaf(lambda t: (t[2], t[0] if t[2] > 0 else t[1])),
               contrast=[beta*weight(t) for t in CUBE])
    return {key: np.asarray(values)*(.96 / max(4., *map(abs, values)))
            for key, values in raw.items()}


def compare(*arrays):
    expected = oracle(*arrays)
    original = [a.copy() for a in arrays]
    actual = alternatives(*arrays)
    assert isinstance(actual, dict) and actual.keys() == expected.keys()
    for k, reference in expected.items():
        assert actual[k].shape == (8,) and np.all(np.isfinite(actual[k]))
        np.testing.assert_allclose(actual[k], reference, rtol=2e-12, atol=2e-13, err_msg=k)
    for a, copy in zip(arrays, original, strict=True):
        np.testing.assert_array_equal(a, copy)
    return actual


def test_every_nonempty_support_and_all_eight_predictions():
    rng = np.random.default_rng(22631)
    for mask in range(1, 256):
        codes = [k for k in range(8) if mask & (1 << k)]
        rows = np.repeat(codes, rng.integers(1, 6, size=len(codes)))
        rng.shuffle(rows)
        p = rng.uniform(.015, .985, size=len(rows))
        p[0] = 1.e-9
        g = rng.integers(2, size=len(p))-p
        h = np.maximum(1.e-6, p*(1.-p))
        compare(g, h, *np.asarray(CUBE)[rows].T)


def test_hessian_centering_by_direction_and_invariance_to_group_intercepts():
    a, b, u = np.asarray(CUBE).T
    p = np.array([.5, .2, .5, .97, .04, .75, .4, .11])
    h = p*(1.-p)
    y = np.array([0., 1., 0., 1., 1., 0., 0., 0.])
    g = y-p
    step = compare(g, h, a, b, u)["contrast"]
    assert np.max(abs(step)) > .01
    np.testing.assert_array_equal(step[a == b], 0.)
    for sign in (-1., 1.):
        group = (a != b) & (a == sign)
        assert h[group] @ step[group] == pytest.approx(0., abs=1.e-14)
    # A shift proportional to h in either stratum is orthogonal to the update.
    shifted = g + h*np.where(a > 0., .7, -1.3)
    shifted[a == b] = 9.
    np.testing.assert_allclose(alternatives(shifted, h, a, b, u)["contrast"], step,
                               atol=1.e-14)


def test_contrast_clip_uses_even_an_unseen_extreme_address():
    # The first disagreement stratum contains only U=+1. Its unseen U=-1
    # has weight 2. In the other stratum both observed weights have magnitude 1.
    codes = [3] + [4, 5]*12
    a, b, u = np.asarray(CUBE)[codes].T
    y = (u > 0.).astype(float)
    p = np.where(y, .1, .9)
    step = compare(y-p, p*(1.-p), a, b, u)["contrast"]
    np.testing.assert_allclose(step, [0., 0., .96, 0., -.48, .48, 0., 0.], atol=1e-14)
    assert max(abs(step[codes])) == pytest.approx(.48)


def test_all_leaf_updates_share_one_scale_per_candidate():
    codes = [0]*75 + [1]*6 + [2]*4 + [4]*2 + [5]*3 + [7]*2
    a, b, u = np.asarray(CUBE)[codes].T
    y = (a < 0.).astype(float)
    p = np.where(y, .02, .98)
    steps = compare(y-p, p*(1.-p), a, b, u)
    for k in ("pair", "switch"):
        assert max(abs(steps[k])) == pytest.approx(.96)
        assert 0. < abs(steps[k][-1]) < .96


def test_zero_step_and_exchanging_experts_with_inverted_gate():
    codes = [1, 2, 2, 2, 3, 4, 4, 5, 6, 7]
    a, b, u = np.asarray(CUBE)[codes].T
    p = np.linspace(.05, .85, len(codes))
    h = p*(1.-p)
    zero = compare(np.zeros_like(p), h, a, b, u)
    for v in zero.values():
        np.testing.assert_array_equal(v, np.zeros(8))
    g = (a*u > 0).astype(float)-p
    old = compare(g, h, a, b, u)
    new = compare(g[::-1], h[::-1], b[::-1], a[::-1], -u[::-1])
    remap = [CUBE.index((y, x, -z)) for x, y, z in CUBE]
    for k in old:
        np.testing.assert_allclose(new[k][remap], old[k], atol=1e-14)
