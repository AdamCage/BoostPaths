"""The fixed-address change of measure in research/official233/identity.md."""
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
from math import exp, log, sqrt
from pathlib import Path

import numpy as np
import pytest

from boostpaths.contrast_paths.integral import solve


def trees(g, h, depth, prior):
    source = Path(__file__).with_name("test_contrast_integral232.py")
    spec = spec_from_file_location("oracle232", source)
    oracle = module_from_spec(spec)
    spec.loader.exec_module(oracle)
    bits = np.array(list(product((0, 1), repeat=depth)))
    return oracle._enumerate(bits, h, np.arange(len(g)), tuple(range(depth)), "pure", prior)


@pytest.mark.parametrize("seed", [1, 21, 233])
def test_posterior_change_of_measure_and_bound(seed):
    rng = np.random.default_rng(seed)
    n = 8
    g, h = rng.normal(0., 4., n), rng.uniform(.25, 5., n)
    if seed == 21:
        g[2] = h[2] = 0.
    ridge, power, prior = 1.8, .64, .72
    u, v, w, q = [], [], [], []
    for p, tree in trees(g, h, 3, prior):
        log_e, mu = np.zeros(2), np.zeros((2, n))
        for _, width, cov in tree:
            # SVD projector in the expanded addresses, rank one even when an
            # address is empty. trace(C H) gives directional curvature.
            j = width-1
            r = ridge+power*(np.diag(cov)@h)
            m = power*(cov@g)/r
            mu[j] += m
            log_e[j] += .5*(power*(g@m)-log(r/ridge))
        u.append(mu[0])
        v.append(mu[1])
        q.append(p*exp(log_e[0]))
        w.append(exp(log_e[1]))
    u, v, q, w = map(np.array, (u, v, q, w))
    q /= q.sum()
    args = dict(ridge=ridge, power=power, prior=prior)
    pure, p_stats = solve(g, h, 3, "pure", **args)
    bridge, b_stats = solve(g, h, 3, "bridge", **args)
    ratio = q@w
    assert ratio == pytest.approx(exp(p_stats[3]-b_stats[3]), rel=2.e-13)
    direct = ((q*w)@v)/ratio
    indirect = (q*(w/ratio-1.))@u
    np.testing.assert_allclose(pure-bridge, direct+indirect, atol=1e-12, rtol=0.)
    var_weight = q@((w/ratio-1.)**2)
    var_logit = q@(((u-q@u)**2)@h)
    assert h@(indirect**2) <= var_weight*var_logit+1.e-12
    assert h@(indirect**2) > 1.e-8 and h@(direct**2) > 1.e-8


@pytest.mark.parametrize("amplitude", [.25, 1., 3., 6.])
def test_pure_update_can_change_only_main_effects(amplitude):
    h = np.full(4, 6.)
    g = amplitude * np.array([1., 1., -1., -1.])
    pure, p_stats = solve(g, h, 2, "pure")
    bridge, b_stats = solve(g, h, 2, "bridge")
    ratio = 1.-.65*.5*(1.-1./sqrt(2.))*exp(-b_stats[3])
    assert ratio == pytest.approx(exp(p_stats[3]-b_stats[3]), abs=1.e-14)
    assert 0. < ratio < 1.
    np.testing.assert_allclose(pure*ratio, bridge, atol=2.e-14, rtol=0.)
    assert np.linalg.norm(pure) > np.linalg.norm(bridge)
    for value in (pure,bridge):
        assert abs(value@np.array([1., -1., -1., 1.])) < 1.e-14
