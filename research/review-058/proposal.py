"""Algebra check only. No external data or search. Run with NumPy."""
import numpy as np


def solve(u, v, g, h, lam=3., alpha=3.):
    """Fixed partitions, one 1 per row of u and v. Unshrunk leaf outputs."""
    w = np.column_stack((u, v))
    z = np.column_stack((u, -v))
    cell = (u.T*h) @ v
    masses = cell[u.argmax(axis=1), v.argmax(axis=1)]
    delta = alpha*lam/(lam+masses)
    lhs = np.diag(w.T @ h + lam) + .5*(z.T*(h*delta)) @ z
    beta = np.linalg.solve(lhs, -w.T @ g)
    return (w @ beta)/2, beta, lhs, delta


def test_solver():
    rng = np.random.default_rng(591257)
    for _ in range(100):
        n = 128
        u, v = (np.eye(j)[rng.integers(j, size=n)] for j in (5, 6))
        g = rng.normal(size=n)
        h = rng.uniform(.01, .25, n)
        x, y = (-(a.T @ g)/(a.T @ h + 3.) for a in (u, v))
        base = (u @ x + v @ y)/2
        np.testing.assert_allclose(solve(u, v, g, h, alpha=0)[0], base, atol=1e-12)
        np.testing.assert_allclose(solve(u, u, g, h)[0], u @ x, atol=1e-12)
        step, beta, lhs, delta = solve(u, v, g, h)
        a, b = u @ beta[:5], v @ beta[5:]
        # Direct derivative of the four terms in the proposed objective.
        grad = np.r_[u.T @ (g+h*step+.5*h*(1+delta)*(a-b)),
                     v.T @ (g+h*step-.5*h*(1+delta)*(a-b))] + 3*beta
        np.testing.assert_allclose(grad, 0., atol=1e-11)
        assert np.linalg.eigvalsh(lhs).min() >= 3.-1e-10
        assert step @ g <= 1e-12


def example(mult):
    sizes = mult*np.array([56, 8, 8, 56])
    counts = mult*np.array([40, 6, 2, 16])
    p = np.repeat(counts/sizes, sizes)
    x = np.repeat([1, 1, -1, -1], sizes)
    z = np.repeat([1, -1, 1, -1], sizes)
    u, v = (np.eye(2)[(a > 0).astype(int)] for a in (x, z))
    y = np.concatenate([np.arange(m) < k for m, k in zip(sizes, counts)])
    g, h = .5-y, np.full(len(y), .25)
    base = solve(u, v, g, h, alpha=0)[0]
    step = solve(u, v, g, h)[0]
    H, c, lam = len(y)/8, (x @ z)/len(y), 3.
    r = np.array([(H+lam)/(H+lam+mass*3*lam/(lam+mass))
                  for mass in (H*(1-c)/2, H*(1+c)/2)])
    np.testing.assert_allclose(step, np.where(x == z, r[0], r[1])*base, atol=1e-12)
    print("B", len(y), "factors", r)
    for name, prob in (("null", .5), ("empirical", p),
                       ("signal only on discordant cells", np.where(x == z, .5, p))):
        def risk(d):
            return np.mean(np.logaddexp(0., .07*d)-prob*.07*d)
        print(name, "coupled minus ordinary", risk(step)-risk(base))


if __name__ == "__main__":
    test_solver()
    for multiple in (1, 4):
        example(multiple)
