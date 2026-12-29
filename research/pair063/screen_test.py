"""063: independent direct enumeration, analytic bounds and adverse cases."""

import numpy as np
from scipy.special import expit
from screen_kernel import advance, constants, encode, fit, path


def root(g, h, ids):
    """Scalar partition criterion, independent of both search kernels."""
    G = np.bincount(ids, weights=g)
    H = np.bincount(ids, weights=h)
    return np.sqrt(np.sum(G * G / (H + 1.0)))


def bound_checks():
    rng = np.random.default_rng(630736)
    count = 0
    tight = 0
    for n in (1, 2, 7, 128, 512):
        for j in range(500):
            g0, g = rng.normal(size=(2, n))
            h0, h = np.exp(rng.uniform(-15, 3, size=(2, n)))
            ids = rng.integers(0, 7, size=n)
            if j % 5 == 1:
                g = 0.7 * g0
            elif j % 5 == 2:
                g = -3.0 * g0 + 0.003 * g
            elif j % 5 == 3:
                h0.fill(0.0)
                h.fill(0.0)
            elif j % 5 == 4:
                g0.fill(0.0)
            coef = constants(g0, h0, g, h, True)
            old = root(g0, h0, ids)
            new = root(g, h, ids)
            base = advance(old, coef, False)
            slab = advance(old, coef, True)
            assert np.isfinite(slab)
            assert new <= slab + 1.0e-11 * (1.0 + new) and slab <= base
            if slab < base - 1.0e-8:
                tight += 1
            count += 1
    assert tight > 0
    return count, tight


def composition():
    """Direct transfer dominates any chain with no fresh exact intermediate score."""
    rng = np.random.default_rng(630738)
    count = tight = 0
    for n in (2, 7, 128, 512):
        for _ in range(60):
            ids = rng.integers(0, 7, size=n)
            g0 = rng.normal(size=n)
            h0 = np.exp(rng.normal(size=n))
            g, h = g0, h0
            start = root(g0, h0, ids)
            current = start
            for step in range(12):
                q = g + 0.1 * rng.normal(size=n)
                k = h * np.exp(0.1 * rng.normal(size=n))
                coef = constants(g, h, q, k, True)
                current = advance(current, coef, True)
                direct_coeff = constants(g0, h0, q, k, True)
                once = advance(start, direct_coeff, True)
                assert root(q, k, ids) <= once + 1.0e-10
                assert once <= current + 1.0e-10
                a, _, s, c, norm, orth = direct_coeff
                radius = start * a
                slope = 0.0
                if radius * norm < c:
                    slope = c / s - radius * orth / np.sqrt(s * (s - radius**2))
                    slope *= np.sign((g0 * q / (k + 1.0 / n)).sum())
                expression = abs(slope) * radius + np.sqrt(
                    np.sum((q - slope * g0) ** 2 / (k + 1.0 / n))
                )
                assert abs(once - expression) < 1.0e-9
                if step:
                    count += 1
                    tight += int(once < current - 1.0e-9)
                g, h = q, k
    return count, tight


def direct(x, y, rounds):
    xt, _, counts, pairs = encode(x, x)
    result = fit(xt, y, counts, pairs, 0, rounds, False)
    states = path(xt, *result[:3])
    rules = [(-1, -1, 0, 0)]
    for j, c in enumerate(counts):
        rules.extend((j, -1, k, 0) for k in range(c - 1))
    for a, b in pairs:
        rules.extend(
            (a, b, k, l) for k in range(counts[a] - 1) for l in range(counts[b] - 1)
        )

    def cells(a, b, u, v):
        return np.array((a >= 0) & (xt[a] > u), dtype=int) + 2 * (
            (b >= 0) & (xt[b] > v)
        )

    partitions = [cells(*rule) for rule in rules]
    old = np.full(len(y), result[0])
    errors = []
    for t in range(rounds):
        p = expit(old)
        g, h = p - y, p * (1.0 - p)
        true = max(root(g, h, ids) ** 2 for ids in partitions)
        ids = cells(*result[1][t])
        errors.extend([abs(true - result[3][t]), abs(root(g, h, ids) ** 2 - true)])
        for k in set(ids):
            where = ids == k
            value = -g[where].sum() / (1.0 + h[where].sum())
            errors.append(abs(value - result[2][t, k]))
        np.testing.assert_allclose(
            states[t], old + 0.04 * result[2][t, ids], rtol=0.0, atol=2.0e-15
        )
        old = states[t]
    for m in (1, 2, 3):
        other = fit(xt, y, counts, pairs, m, rounds, True)
        for k in range(5):
            np.testing.assert_array_equal(result[k], other[k])
    assert max(errors) < 1.0e-11
    return len(rules) * rounds, max(errors)


def run():
    rng = np.random.default_rng(630737)
    matrix = rng.normal(size=(37, 5))
    a = np.sign(matrix[:, 0])
    b = np.sign(matrix[:, 1])
    tied = np.column_stack([a, b, a, b, a * b * 0])
    sizes = []
    for q in (np.ones_like(matrix), tied[:, :1], tied, np.round(matrix), matrix):
        for y in (
            rng.integers(2, size=37).astype(float),
            (a * b > 0).astype(float),
            np.ones(37),
        ):
            sizes.append(direct(q, y, 20))
    binary = np.tile(np.array([[0, 0], [0, 1], [1, 0], [1, 1]]), (32, 1))
    x = np.column_stack([binary, binary])
    y = (x[:, 0] != x[:, 1]).astype(float)
    xt, test, counts, pairs = encode(x, x)
    assert np.array_equal(xt, test)
    for m in range(4):
        result = fit(xt, y, counts, pairs, m, 128, True)
        assert np.all(result[1][:, :2] == [0, 1])
    print("Partition bounds and strict improvements", bound_checks())
    print("Direct vs composed, checked and strictly tighter", composition())
    print(
        "Scalar scores and max discrepancy",
        sum(n for n, _ in sizes),
        max(x for _, x in sizes),
    )
    print("Exactly tied copies selected the same earliest pair throughout")


if __name__ == "__main__":
    run()
