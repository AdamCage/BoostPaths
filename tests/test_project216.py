"""Reference projections and exhaustive joint-prior checks for the 216 kernels."""
from itertools import product
from math import log, prod

import numpy as np
import pytest

from boostpaths.prefix_paths.kernel import estimate as prefix
from boostpaths.projected_paths.kernel import integrate, project, proposals


RIDGE, POWER = 4., .68


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=4e-12, atol=4e-12)


def projector(design, h):
    """H-orthogonal projection via a Euclidean projector in whitened row space."""
    root = np.sqrt(h)
    a = root[:, None]*design
    return (a @ np.linalg.pinv(a))*root[None, :]/root[:, None]


def solve(cov, ids, g, h):
    """Gaussian integral on observation space, with prior covariance over all addresses."""
    root = np.sqrt(POWER*h)
    y = root*g/h
    system = np.eye(len(y)) + root[:, None]*cov[np.ix_(ids, ids)]*root[None, :]
    innovation = np.linalg.solve(system, y)
    sign, logdet = np.linalg.slogdet(system)
    assert sign == 1
    return cov[:, ids] @ (root*innovation), .5*(y @ (y-innovation) - logdet)


def test_projection_matches_weighted_orthogonal_projectors():
    # A missing child, a parent with a single child and another entirely empty.
    ids = np.array([0, 0, 0, 1, 1, 2, 2, 3, 5, 5, 7, 7])
    codes = np.array([0, 1, 1, 2, 3, 0, 2, 1, 2, 0, 1, 4])
    rng = np.random.default_rng(216)
    g, h = rng.normal(size=len(ids)), rng.uniform(.03, 1., len(ids))
    child, parent = np.eye(12)[ids], np.eye(4)[ids//3]
    labels = np.eye(6)[codes]
    hist = child.T @ (labels*h[:, None])
    coordinates = projector(child, h)-projector(parent, h)
    close(coordinates @ coordinates, coordinates)
    close(h[:, None]*coordinates, coordinates.T*h[None, :])
    close(parent.T @ (h[:, None]*coordinates), 0.)
    basis = np.linalg.pinv(child) @ coordinates @ labels
    v, z = solve(basis @ basis.T / RIDGE, ids, g, h)
    delta, evidence, active = project(hist, child.T @ g, 3, RIDGE, POWER)
    assert active
    close(delta, v)
    close(z, evidence)
    close(delta[[4, 6, 7, 8, 9, 10, 11]], 0.)
    # Neither a permutation of the latent labels nor parent offsets affect the result.
    shifted = g + h*(parent @ np.arange(4))
    other, score, _ = project(hist[:, ::-1].copy(), child.T @ shifted, 3, RIDGE, POWER)
    close(other, delta)
    close(score, z)


def test_no_latent_signal_and_zero_gradient():
    hist = np.outer(np.arange(6.), [2., 1., 3.])
    grad = np.arange(6.)
    v, z, active = project(hist, grad, 3, RIDGE, POWER)
    assert not active and z == 0.
    close(v, 0.)
    hist[5, 1] += 1.
    v, z, active = project(hist, grad*0., 3, RIDGE, POWER)
    assert active and z < 0.
    close(v, 0.)


def histogram(ids, fan, h, labels):
    """Build the input to integrate independently of proposals."""
    width = np.cumprod([1, *fan])
    hist = np.zeros((sum(width), 16))
    dims = np.array([a.shape[1] for a in labels], dtype=np.int64)
    for j, a in enumerate(labels):
        addresses = ids // prod(fan[j+1:])
        block = np.eye(width[j+1])[addresses].T @ (h[:, None]*a)
        start = sum(width[:j+1])
        hist[start:start+len(block), :dims[j]] = block
    return hist, dims


@pytest.mark.parametrize("kind", range(1, 9))
def test_proposals_code_histograms(kind):
    rng = np.random.default_rng(216)
    n = 333
    sizes = np.array([32, 16, 16, 16, 16])
    grid = np.stack([rng.integers(s, size=n) for s in sizes]).astype(np.uint8)
    coords = np.tile(np.arange(32, dtype=np.int32), (5, 1))
    coords[1, :16] = np.arange(16)**2//16
    a, b, c, d = (coords[i, grid[i]].astype(int) for i in range(1, 5))
    u, v = 2*a-15, 2*b-15
    raw = {1: grid[1].astype(int), 2: 4*(a//4)+b//4,
           3: 4*(a//8)+2*(b//8)+c//8, 4: 8*(a//8)+4*(b//8)+2*(c//8)+d//8,
           5: a+b, 6: 15+a-b, 7: (u*v+225)//15, 8: (u*u+v*v)//15}[kind]
    size = 8 if kind == 3 else 16 if kind <= 4 else 31
    k = min(size, 16)
    labels = [np.eye(16)[grid[0]//2], np.eye(k)[raw*k//size]]
    # The second-level transformation is active only in the second parent.
    nodes = np.array([[1, 0, 0, 0, 0], [0, 0, 0, 0, 0], [kind, 1, 2, 3, 4]], np.int32)
    fan = np.array([2, 3])
    ids = np.where(grid[0] < 16, 0, 3+raw % 3)
    g, h = rng.normal(size=n), rng.uniform(.03, 1., n)
    args = grid, sizes, coords, nodes, fan, ids, g, h, np.arange(n//2), 1
    hist, dims = proposals(*args)
    expected, widths = histogram(ids, fan, h, labels)
    close(hist, expected)
    np.testing.assert_array_equal(dims, widths)
    if kind == 1:
        nodes[1] = [1, 3, 0, 0, 0]
        with pytest.raises(ValueError, match="Multiple tests"):
            proposals(*args)
        nodes[1:] = 0
        with pytest.raises(ValueError, match="Empty level"):
            proposals(*args)


@pytest.mark.parametrize("size", [4, 32])
def test_prototype_chosen_on_draw_histogram_uses_all_rows(size):
    raw = np.tile(np.arange(size), 12)
    high = raw % 2 == 0 if size == 4 else raw >= 8
    draw = np.arange(0, 4*size)
    # The complement strongly favors a different partition. Fitting on all
    # rows would therefore change the histogram for either code alphabet.
    other = raw >= (2 if size == 4 else 24)
    g = np.where(other, 1., -1.)
    g[draw] = np.where(high[draw], 1., -1.)
    h = np.full(len(g), .25)
    ids = (raw >= size//2).astype(int)
    fan = np.array([2])
    args = (raw[None, :].astype(np.uint8), np.array([size]),
            np.zeros((1, size), np.int32), np.array([[1, 0, 0, 0, 0]], np.int32),
            fan, ids, g, h, draw, 2)
    hist, dims = proposals(*args)
    expected, _ = histogram(ids, fan, h, [np.eye(2)[high.astype(int)]])
    close(hist, expected)
    np.testing.assert_array_equal(dims, [2])
    leaked, _ = proposals(*args[:8], np.arange(len(g)), 2)
    assert not np.allclose(leaked, expected)
    # With no usable mass on the pilot there is only one latent label.
    collapsed, dims = proposals(*args[:8], draw[:1], 2)
    np.testing.assert_array_equal(dims, [1])
    close(collapsed[1:, 0], np.bincount(ids, weights=h))


def problem(fan, used):
    rng = np.random.default_rng(123)
    ids = np.repeat(used, 3)
    g, h = rng.normal(size=len(ids)), rng.uniform(.06, .48, len(ids))
    labels = [np.eye(4)[rng.integers(4, size=len(ids))] for _ in fan]
    return ids, np.array(fan, dtype=np.int64), g, h, labels


def designs(args):
    """Conditional-level covariance on every leaf address in the tree."""
    ids, fan, _, h, labels = args
    leaves = np.array(list(product(*(range(k) for k in fan))), dtype=int)
    nodes, local, shared = [], {}, {}
    for j, r in enumerate(fan):
        parent = np.eye(prod(fan[:j]))[ids // prod(fan[j:])]
        children = np.eye(prod(fan[:j+1]))[np.arange(len(leaves)) // prod(fan[j+1:])]
        child = children[ids]
        x = (projector(child, h)-projector(parent, h)) @ labels[j]
        if np.max(np.abs(x)) > 1e-12:
            out = children @ np.linalg.pinv(child) @ x
            shared[j] = out @ out.T / RIDGE
        for p in product(*(range(k) for k in fan[:j])):
            nodes.append(p)
            through = (leaves[:, :j] == np.array(p)).all(axis=1)
            branches = np.eye(r)[leaves[:, j]] * through[:, None]
            mass = h @ branches[ids]
            rank = np.count_nonzero(mass)-1
            if rank < 1:
                continue
            q = np.diag((mass > 0).astype(float)) - np.outer(mass, mass)/(mass@mass)
            cov = branches @ q @ branches.T
            scale = POWER * h @ np.diag(cov)[ids] / rank
            local[p] = cov, scale
    return nodes, local, shared


def brute(args, prior, free):
    """All allowed masks, shared gates, local gates and independent local scales."""
    ids, fan, g, h, _ = args
    nodes, local, shared = designs(args)
    depth, size = len(fan), prod(fan)
    masks = list(range(1 << depth)) if free else [(1 << j)-1 for j in range(depth+1)]
    logs, vectors = [], []
    for pos, mask in enumerate(masks):
        pooled = [bool(mask & (1 << j)) for j in range(depth)]
        levels = [j for j in shared if pooled[j]]
        addresses = [p for p in local if not pooled[len(p)]]
        for flags in product((False, True), repeat=len(levels)):
            enabled = dict(zip(levels, flags))
            mass = prod(prior if b else 1.-prior for b in flags)/len(masks)
            base = np.zeros((size, size))
            for j, on in enabled.items():
                if on:
                    base += shared[j]
            # Enumerating even unreachable states integrates them to unit mass.
            for options in product((None, 0., .25, 2.), repeat=len(addresses)):
                states = dict(zip(addresses, options))
                prob = mass*prod(1.-prior if c is None else prior/3 for c in options)
                joint, keep = base.copy(), []
                for p in nodes:
                    j = len(p)
                    if pooled[j]:
                        keep.append(enabled.get(j, False))
                        continue
                    alive = True
                    # Only ancestors up to the nearest intervening shared level
                    # matter, even when that shared level's own gate is closed.
                    for k in range(j, -1, -1):
                        if pooled[k]:
                            break
                        if states.get(p[:k], 0.) is None:
                            alive = False
                            break
                    keep.append(alive)
                    if alive and p in local:
                        block, scale = local[p]
                        joint += block / (RIDGE + states[p]*scale)
                v, z = solve(joint, ids, g, h)
                logs.append(z+log(prob))
                vectors.append(np.r_[v, keep, pooled, np.arange(len(masks)) == pos])
    weights = np.exp(np.asarray(logs)-max(logs))
    out = np.average(vectors, weights=weights, axis=0)
    intercept = POWER*g.sum()/(RIDGE+POWER*h.sum())
    z = max(logs)+log(weights.sum())
    end = size+len(nodes)
    return (intercept+out[:size], out[size:end], np.array([p in local for p in nodes]),
            z, out[end:end+depth], out[end+depth:])


def run(args, prior, free, ordinal=False):
    ids, fan, g, h, labels = args
    hist, dims = histogram(ids, fan, h, labels)
    return integrate(ids, fan, g, h, RIDGE, POWER, prior, hist, dims, ordinal, free)


@pytest.mark.parametrize("free", [False, True])
@pytest.mark.parametrize("fan,used,prior", [
    ((2, 2, 2, 2), [0, 1, 3, 7, 15], .29),
    ((2, 3, 2), [0, 1, 3, 7, 9], .81),
    ((2, 2, 2), [0, 1, 2, 3], .07),
])
def test_all_masks_scales_and_gate_assignments(free, fan, used, prior):
    args = problem(fan, used)
    expected = brute(args, prior, free)
    actual = run(args, prior, free)
    for v, target in zip(actual, expected, strict=True):
        close(v, target)
    ids, _, g, h, _ = args
    step, keep, _, _, prob, w = actual
    close(h @ step[ids], h.sum()*POWER*g.sum()/(RIDGE+POWER*h.sum()))
    close(w.sum(), 1.)
    assert all(v.min() >= 0. and v.max() <= 1.+1e-14 for v in (keep, prob, w))


def test_absent_common_direction_still_separates_local_segments():
    args = problem((2, 2, 2), [0, 1, 2, 4])
    args[-1][1] = np.ones((len(args[0]), 1))
    for got, expected in zip(run(args, .22, True), brute(args, .22, True), strict=True):
        close(got, expected)


@pytest.mark.parametrize("used", [range(12), [0, 2, 4, 5, 8, 11], [1]])
def test_prefix_ordinal_against_214(used):
    args = problem((2, 3, 2), used)
    step, q, active, z, prob, weights = run(args, .63, False, ordinal=True)
    ref = prefix(*args[:4], RIDGE, POWER, .63, True, -1)
    for x, y in zip((step, q, active, z, weights), ref, strict=True):
        close(x, y)
    close(prob, [sum(weights[j+1:]) for j in range(3)])


@pytest.mark.parametrize("free", [True, False])
def test_branch_code_basis_and_ordinal_agree_on_observed_cells(free):
    args = problem((2, 3, 2), [0, 1, 2, 5, 6, 8, 11])
    ids, fan, _, _, labels = args
    labels[:] = [np.eye(r)[a] for r, a in zip(fan, np.unravel_index(ids, tuple(fan)))]
    projected = run(args, .38, free)
    ordinal = run(args, .38, free, ordinal=True)
    # Ordinal borrows across empty children. Projection uses a zero value
    # on unobserved children, which the training design cannot identify.
    close(projected[0][ids], ordinal[0][ids])
    assert np.max(np.abs(projected[0]-ordinal[0])) > 1e-6
    for x, y in zip(projected[1:], ordinal[1:], strict=True):
        close(x, y)


@pytest.mark.parametrize("free", [True, False])
def test_transfer_survives_parent_dependent_relabeling(free):
    args = problem((2, 3, 2), [0, 1, 3, 5, 6, 7, 9, 10])
    ids, fan, g, h, labels = args
    a, b, c = np.unravel_index(np.arange(12), tuple(fan))
    first, second, third = 1-a, (b+1+2*a) % 3, (c+a+b) % 2
    leaves = (first*3+second)*2+third
    nodes = np.r_[0, 1+first[::6], 3+(first*3+second)[::2]]
    renamed = (leaves[ids], fan, g, h, labels)
    v, p, active, z, shared, w = run(args, .4, free)
    u, q, other, log_z, prob, weights = run(renamed, .4, free)
    close(v, u[leaves])
    close(p, q[nodes])
    np.testing.assert_array_equal(active, other[nodes])
    close(z, log_z)
    close(shared, prob)
    close(w, weights)
    # Without a common latent basis the numbering itself affects the model.
    old = run(args, .4, free, ordinal=True)[0]
    new = run(renamed, .4, free, ordinal=True)[0]
    assert np.max(np.abs(old[ids]-new[leaves[ids]])) > 1e-6


@pytest.mark.parametrize("fan", [(), (2, 3, 2, 2)])
@pytest.mark.parametrize("free", [True, False])
def test_empty_or_degenerate_has_prior_over_masks(fan, free):
    args = problem(fan, [0])
    _, _, g, h, _ = args
    v, _, active, z, prob, w = run(args, .9, free)
    close(v, POWER*g.sum()/(RIDGE+POWER*h.sum()))
    assert not active.any()
    close(z, 0.)
    count = 2**len(fan) if free else len(fan)+1
    close(w, np.full(count, 1./count))
    close(prob, [.5 if free else (len(fan)-j)/count for j in range(len(fan))])
