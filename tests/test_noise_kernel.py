"""Independent per-row enumeration of the frozen-node controls."""
import numpy as np
import pytest

pytest.importorskip("numba")
from boostpaths.noise_kernel import MODES, select


def _oracle(bins, ids, g, h, xi, k, mode, eps, tau, l2, nmin, hmin, draws):
    """No histograms, differencing of right sums, pruning or cached parent."""
    method = MODES[mode]
    q_grad = g + tau*np.sqrt(h)*xi

    def value(rows, grad):
        if not len(rows):
            return 0.
        return grad[rows].sum()**2 / (h[rows].sum()+l2)

    candidates = []
    sampled = []
    for j in range(bins.shape[1]):
        group = []
        for b in sorted(set(bins[ids, j]))[:-1]:
            side = bins[:, j] <= b
            left, right = ids[side[ids]], ids[~side[ids]]
            if min(len(left), len(right)) < nmin or min(h[left].sum(), h[right].sum()) < hmin:
                continue

            def score(rows, grad):
                return (value(rows[side[rows]], grad) + value(rows[~side[rows]], grad)
                        - value(rows, grad))

            q = score(ids, g)
            if method in ("shared", "independent"):
                coeff = []
                for i in ids:
                    child = left if side[i] else right
                    coeff.append(2.*np.sqrt(h[i])*(g[child].sum()/(h[child].sum()+l2)
                                                   - g[ids].sum()/(h[ids].sum()+l2)))
                jitter = (np.dot(coeff, xi[ids]) if method == "shared"
                          else np.linalg.norm(coeff)*draws[j, b])
                rank = q+tau*jitter
            elif method == "quadratic":
                rank = score(ids, q_grad)
            elif method == "uniform":
                rank = draws[j, b]
            elif method in ("delete", "delete_half"):
                worst = min([q]+[score(ids[ids != i], g) for i in ids])
                rank = worst if method == "delete" else .5*(q+worst)
            else:
                rank = q
            group.append((j, int(b), q, rank))
        if group:
            sampled.append(max(group, key=lambda a: draws[a[0], a[1]]))
        candidates.extend(group)
    positive = [c for c in candidates if c[2] > 0.]
    plain = max(positive, key=lambda c: c[2], default=(-1, -1, 0., 0.))
    deleted = method in ("delete", "delete_half")
    if method == "extra":
        admitted = [c for c in sampled if c[2] > 0.]
    elif deleted:
        admitted = positive
    else:
        admitted = [c for c in positive if c[2] >= (1.-eps)*plain[2]]
    if method not in ("extra", "delete", "delete_half") and (
            eps == 0. or (tau == 0. and method != "uniform")):
        selected = plain
    else:
        selected = max(admitted, key=lambda c: c[3], default=(-1, -1, 0., 0.))
    if deleted and selected[3] <= 0.:
        selected = -1, -1, 0., 0.
    return (*selected[:3], selected[3] if deleted else selected[2], plain[2],
            len(admitted), len(candidates), *plain[:2])


@pytest.mark.parametrize("method", MODES)
@pytest.mark.parametrize("layout", ["C", "F"])
def test_row_oracle_on_nonlocal_indices(method, layout):
    rng = np.random.default_rng(411)
    for rep in range(10):
        n, p, k = 38, 5, 6
        bins = np.array(rng.integers(0, k, (n, p)), dtype=np.uint8, order=layout)
        bins[bins == 3] = 4  # internal empty bins
        ids = rng.permutation(n)[:24].astype(np.int64)
        prob = rng.uniform(.03, .97, n)
        g = prob-rng.binomial(1, prob)
        h = prob*(1.-prob)
        eps = (0., .1, .6, 1., .25)[rep % 5]
        tau = .3 if rep != 6 else 0.
        args = (bins, ids, g, h, rng.normal(size=n), k, MODES.index(method),
                eps, tau, 1.5 if rep % 2 else 0., 3, .25, rng.normal(size=(p, k)))
        out = select(*args)
        expected = _oracle(*args)
        assert out[:2] == expected[:2] and out[5:] == expected[5:]
        np.testing.assert_allclose(out[2:5], expected[2:5], rtol=2e-13, atol=1e-13)
        if method not in ("extra", "delete", "delete_half"):
            assert out[3] == out[2] and out[4] >= out[2] >= (1.-eps)*out[4]


def _pick(method, bins, g, *, xi=None, draws=None, eps=.5, tau=1.,
          l2=1., nmin=1, hmin=0., k=None):
    g = np.asarray(g, float)
    bins = np.asarray(bins, np.uint8).reshape((len(g), -1))
    k = int(bins.max())+1 if k is None else k
    if xi is None:
        xi = np.zeros(len(g))
    if draws is None:
        draws = np.zeros((bins.shape[1], k))
    return select(bins, np.arange(len(g), dtype=np.int64), g, np.full(len(g), .25),
                  np.asarray(xi, float), k, MODES.index(method), eps, tau, l2, nmin, hmin,
                  np.asarray(draws, float))


def test_exact_duplicate_and_swapped_sides_share_noise():
    b = np.repeat([0, 1], 4)
    bins = np.column_stack([b, b, 1-b])
    g = np.where(b, -.5, .5)
    draws = [[-1.], [1.], [0.]]
    for mode in ("plain", "shared", "quadratic"):
        r = _pick(mode, bins, g, xi=np.arange(8), draws=draws)
        assert r[:2] == (0, 0) and r[5:] == (3, 3, 0, 0)
    for mode in ("independent", "uniform"):
        r = _pick(mode, bins, g, draws=draws)
        assert r[:2] == (1, 0) and r[5:] == (3, 3, 0, 0)
        assert r[2] == r[3] == r[4]
        assert _pick(mode, bins, g, draws=draws, eps=0.)[:2] == (0, 0)


def test_noisy_score_does_not_change_acceptance_or_queue():
    b = [0, 0, 1, 1]
    g = [.5, .5, -.5, -.5]
    plain = _pick("plain", b, g)
    # Shared added linear term is -20Q here. Exact perturbation with
    # xi=-2g gives all-zero gradients. Both must keep the original Q.
    for mode in ("shared", "independent", "uniform", "quadratic"):
        xi = -np.asarray(g)*(2. if mode == "quadratic" else 20.)
        assert _pick(mode, b, g, xi=xi, draws=[[-10.]]) == plain
        null = _pick(mode, b, np.zeros(4), xi=xi, draws=[[10.]])
        assert null == (-1, -1, 0., 0., 0., 0, 1, -1, -1)


def test_zero_noise_or_zero_eps_plain_identity_and_count():
    b = [0, 0, 1, 1, 2, 2]
    g = [.5, .5, -.25, -.25, -.25, -.25]
    for eps in (0., .05, 1.):
        ref = _pick("plain", b, g, eps=eps)
        assert ref[5:7] == ((2 if eps == 1. else 1), 2)
        for method in ("shared", "independent", "quadratic"):
            assert _pick(method, b, g, eps=eps, tau=0., xi=[],
                         draws=np.empty((0, 0))) == ref
    # Overwhelming priority on the second cut cannot override the gate.
    assert _pick("uniform", b, g, eps=.05, draws=[[0., 1.]])[:2] == (0, 0)
    assert _pick("uniform", b, g, eps=1., draws=[[0., 1.]])[:2] == (0, 1)


def test_extra_subsamples_before_gain_and_respects_bins():
    b = [0, 0, 2, 2, 3, 3]
    g = [.5, .5, -.5, -.5, 0., 0.]
    r = _pick("extra", b, g, draws=[[0., 1000., 2.]])
    assert r[:4] == (-1, -1, 0., 0.) and r[4] > 0 and r[5:] == (0, 2, 0, 0)
    r = _pick("extra", b, g, draws=[[2., 1000., 2.]])
    assert r[:2] == (0, 0) and r[5:7] == (1, 2)
    assert _pick("plain", b, g, nmin=3)[6] == 0
    assert _pick("plain", b, g, hmin=.5)[6] == 2
    assert _pick("plain", b, g, hmin=.51)[6] == 0


def test_delete_can_stop_and_does_not_recheck_leaf_sizes_after_deletion():
    # The sole candidate is driven by the single nonzero gradient. Deleting
    # that row gives zero. Setting nmin=2 must not discard this deletion.
    b, g = [0, 0, 1, 1], [.5, 0., 0., 0.]
    r = _pick("delete", b, g, nmin=2, hmin=.5)
    assert r[:4] == (-1, -1, 0., 0.) and r[4] > 0 and r[5:] == (1, 1, 0, 0)
    half = _pick("delete_half", b, g, nmin=2, hmin=.5)
    assert half[:2] == (0, 0) and half[3] == .5*half[2]
    # Removing a singleton child at L2=0 leaves zero contrast.
    assert _pick("delete", [0, 1], [.5, -.5], l2=0.)[:2] == (-1, -1)


def test_checked_inputs_and_empty_bins():
    for method in MODES:
        assert _pick(method, [0, 0], [.5, -.5]) == (-1, -1, 0., 0., 0., 0, 0, -1, -1)
    for params in ({"k": 2}, {"eps": -1.}, {"tau": np.nan}, {"nmin": 0}):
        with pytest.raises(ValueError):
            _pick("plain", [0, 2], [.5, -.5], **params)
    with pytest.raises(ValueError):
        _pick("shared", [0, 2], [.5, -.5], xi=[])
    with pytest.raises(ValueError):
        _pick("independent", [0, 2], [.5, -.5], draws=[[0.]])
