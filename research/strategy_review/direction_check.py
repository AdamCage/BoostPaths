"""Algebra and counterexamples for the proposed update. No generalization experiment."""
import numpy as np
from scipy.special import expit
from scipy.linalg import block_diag
from pathlib import Path
import csv

HERE = Path(__file__).parent


def basis(d, ridge=1.):
    # d contains pilot differences on rows of this fold only
    c = d - d.mean(axis=0)
    return np.linalg.solve(np.linalg.cholesky(c.T @ c + ridge*np.eye(c.shape[1])), c.T).T


def solve(features, leaf, g, h, beta, lam):
    m = leaf.max()+1
    diag = np.bincount(leaf, weights=h, minlength=m)+beta
    u = np.zeros((m, features.shape[1]))
    np.add.at(u, leaf, features)
    b = np.bincount(leaf, weights=g, minlength=m)
    a = np.diag(diag)+lam*(u @ u.T)
    w = np.linalg.solve(a, -b)
    return w, -.5*(b @ w)


def trials():
    rng = np.random.default_rng(81573)
    rows = []
    for r in range(512):
        n = 48
        y = rng.integers(0, 2, n)
        z = rng.normal(size=n)
        g = expit(z)-y
        h = np.full(n, .25)
        b, lam = 1., 1.
        parts = [rng.normal(size=(16, 4)) for i in range(3)]
        if r % 2:
            parts[0][:, 1] = parts[0][:, 0]
        if r % 3 == 0:
            parts[1] *= 0.
        f = block_diag(*(basis(x) for x in parts))
        p = f @ f.T
        np.testing.assert_allclose(p @ np.ones(n), 0., atol=1e-12)
        assert np.linalg.eigvalsh(p)[-1] < 1+1e-12
        leaf = rng.permutation(np.arange(n) % (2+r % 7))
        zmat = np.eye(leaf.max()+1)[leaf]
        w, gain = solve(f, leaf, g, h, b, lam)
        w0, gain0 = solve(f, leaf, g, h, b, 0.)
        direct = np.linalg.solve(zmat.T @ (np.diag(h)+lam*p) @ zmat+b*np.eye(len(w)), -zmat.T @ g)
        diff = np.abs(direct-w).max()
        assert diff < 1e-12
        np.testing.assert_allclose(w0, -(zmat.T @ g)/(zmat.T @ h + b), atol=1e-12)
        assert gain0 >= gain-1e-12
        def loss(u):
            return (np.logaddexp(0., u)-y*u).sum()
        drop = loss(z)-loss(z+w[leaf])
        assert drop >= gain-1e-12
        # Compare two roots at identical gradients to see if the criterion can change a decision.
        arms = [rng.permutation(np.arange(n) % 2) for _ in range(2)]
        choices = [np.argmax([solve(f, a, g, h, b, reg)[1] for a in arms]) for reg in (0., lam)]
        rows.append(dict(r=r, error=diff, gain=gain, gain0=gain0, drop=drop,
                         changed=int(choices[0] != choices[1])))
    return rows


if __name__ == "__main__":
    data = trials()
    print("512 states. Max error", max(a["error"] for a in data),
          "changed root choices", sum(a["changed"] for a in data))
    with (HERE/"direction_checks.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=data[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
