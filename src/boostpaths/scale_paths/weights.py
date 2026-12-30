"""Joint logit stacking with a KL penalty on the path simplex."""
from numbers import Real

import numpy as np
from scipy.special import expit


def _inputs(z, y, prior, strength):
    if (isinstance(strength, bool) or not isinstance(strength, Real)
            or not np.isfinite(strength) or strength <= 0):
        raise ValueError("Expected finite positive strength")
    x, labels, old = (np.asarray(a, dtype=np.float64) for a in (z, y, prior))
    if x.ndim != 2 or not min(x.shape) or not np.isfinite(x).all():
        raise ValueError("Expected a finite nonempty logit matrix")
    if labels.shape != (len(x),) or not ((labels == 0) | (labels == 1)).all():
        raise ValueError("Expected one binary label per row")
    if (old.shape != (x.shape[1],) or not np.isfinite(old).all()
            or np.any(old < 0) or old.max() == 0):
        raise ValueError("Expected one nonnegative prior per path and positive total mass")
    old = old / old.max()
    base = .95 * (old / old.sum()) + .05 / len(old)
    return x, 1. - 2.*labels, base


def _state(q, logbase, design, strength):
    # q stores log(w/base) up to an additive constant, even for paths whose
    # probability underflows. Use a normalized softmax for the primal step.
    a = logbase + q
    a -= a.max()
    w = np.exp(a)
    total = w.sum()
    w /= total
    margin = np.einsum("ij,i->j", design, w)
    kl = w @ (a - np.log(total) - logbase)
    value = np.logaddexp(0., margin).sum() + strength*kl
    return w, margin, value


def mix(z, y, prior, strength=4.):
    """Minimize summed logistic loss plus strength times KL to a smoothed prior.

    z has one validation row per binary label and one logit column per path.
    Inputs are never modified. The returned vector mixes logits.
    """
    x, sign, base = _inputs(z, y, prior, strength)
    if len(base) == 1:
        return np.ones(1)
    strength = float(strength)
    logbase = np.log(base)
    design = np.ascontiguousarray(x.T * sign)
    q = np.zeros(len(base))
    eye = np.eye(len(q) - 1)
    w, margin, value = _state(q, logbase, design, strength)
    pivot = -1
    for _ in range(256):
        # Use the heaviest path as the dependent variable. This avoids
        # subtracting enormous log ratios of two non-negligible paths.
        if pivot == -1 or w[pivot] < .5*w.max():
            pivot = int(w.argmax())
            free = np.flatnonzero(np.arange(len(base)) != pivot)
            contrasts = design[free]
            contrasts -= design[pivot]
            q -= q[pivot]
        p = expit(margin)
        gradient = np.einsum("ij,j->i", contrasts, p)
        residual = gradient + strength*q[free]
        if np.max(np.abs(residual)) <= 1.e-10 * strength:
            break

        # The Jacobian of the KKT equations in log ratios is H S + strength I,
        # where S is the derivative of the simplex weights with respect to q.
        h = p*expit(-margin)
        gram = np.einsum("ij,kj->ik", contrasts, contrasts*h)
        tail = w[free]
        jac = np.diag(tail) - np.outer(tail, tail)
        step = np.linalg.solve(gram @ jac + strength*eye, -residual)
        if np.max(np.abs(step)) <= 1.e-8 and np.max(np.abs(jac @ step)) <= 5.e-14:
            break

        # A local Newton step follows a straight line in weight space. For
        # larger moves follow the log-ratio line to preserve positivity.
        slack = 64 * np.finfo(float).eps * max(1., abs(value), strength)
        scale = 1.
        centered = np.r_[0., step] - tail @ step
        for _ in range(64):
            d = scale * centered
            candidate = q.copy()
            if np.min(d) > -.9 and np.max(d) < 10:
                delta = np.log1p(d)
                candidate[free] += delta[1:] - delta[0]
            else:
                candidate[free] += scale*step
            new, eta, loss = _state(candidate, logbase, design, strength)
            change = residual @ (new[free] - tail)
            if change <= slack and loss <= value + 1.e-4*change + slack:
                q, w, margin, value = candidate, new, eta, loss
                break
            scale *= .5
        else:
            raise ArithmeticError("Path mixture line search failed")
    else:
        raise ArithmeticError("Path mixture did not converge")
    return w
