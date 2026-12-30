"""Objective cost of violating a strict affine contrast of RelayBoost corrections.

The path, validation logits and calibration design are held fixed. This is a
floating-point implementation of strong convexity bounds, not interval arithmetic.
"""
from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from .model import PRECISION


_EPS = np.finfo(float).eps


@dataclass(frozen=True)
class Certificate:
    """Bounds in summed penalized loss units, with coefficients in original units.

    index is the zero-based contrast of the best feasible witness. Both are
    None if failure is impossible. solved counts constrained optimizations.
    """
    lower: float
    upper: float
    witness: np.ndarray | None
    optimum: np.ndarray
    index: int | None
    solved: int


class _Loss:
    """Signed logits and whitened coefficients w = sqrt(precision) * theta."""

    def __init__(self, raw, y, x):
        x, y, raw = (np.asarray(a, dtype=float) for a in (x, y, raw))
        if (x.ndim != 2 or not x.shape[0] or x.shape[1] not in (2, 4)
                or raw.shape != (len(x),) or y.shape != raw.shape
                or not np.isfinite(x).all() or not np.isfinite(raw).all()
                or not np.isin(y, (0., 1.)).all()):
            raise ValueError("Expected finite calibration data, binary labels and 2 or 4 columns")
        self.scale = np.sqrt(PRECISION[:x.shape[1]])
        sign = 1. - 2.*y
        self.raw = sign*raw
        self.x = x/self.scale * sign[:, None]
        self.eye = np.eye(x.shape[1])
        self.grad_scale = np.linalg.norm(np.abs(self.x).sum(axis=0))

    def grad_error(self, w):
        return 64.*_EPS*(1. + self.grad_scale + np.linalg.norm(w))

    def cost(self, w):
        return np.logaddexp(0., self.raw + self.x @ w).sum() + .5*(w @ w)

    def derivatives(self, w):
        z = self.raw + self.x @ w
        p = expit(z)
        g = w + self.x.T @ p
        h = self.eye + self.x.T @ ((p*expit(-z))[:, None]*self.x)
        return g, h

    def minimize(self, w, basis):
        """Damped Newton in an orthonormal basis of the allowed directions."""
        value = self.cost(w)
        for _ in range(100):
            g, h = self.derivatives(w)
            tangent = basis.T @ g
            if np.linalg.norm(tangent) <= 1.e-10 + self.grad_error(w):
                return w, g, h
            step = basis @ np.linalg.solve(basis.T @ h @ basis, tangent)
            slope = g @ step
            rate = 1.
            for _ in range(60):
                candidate = w - rate*step
                q = self.cost(candidate)
                if q <= value - 1.e-4*rate*slope + 16.*_EPS*max(1., value):
                    if np.array_equal(candidate, w):
                        return w, g, h
                    w, value = candidate, q
                    break
                rate *= .5
            else:
                raise ArithmeticError("No descent on calibration subspace")
        raise ArithmeticError("Calibration subspace iteration limit")

    def difference(self, v, w):
        """Compute J(w)-J(v) without subtracting two extensive objective values."""
        step = w-v
        z, d = self.raw + self.x @ v, self.x @ step
        small = np.abs(d) <= .5
        terms = np.empty_like(d)
        terms[small] = np.log1p(expit(z[small])*np.expm1(d[small]))
        # Remove the linear part first for two large positive logits.
        a, b = z[~small], d[~small]
        sign = np.where(a > 0., -1., 1.)
        terms[~small] = (np.where(a > 0., b, 0.) + np.logaddexp(0., sign*(a+b))
                         - np.logaddexp(0., sign*a))
        diff = terms.sum() + .5*((w+v) @ step)
        error = 64.*_EPS*(np.abs(d).sum() + (np.abs(w)+np.abs(v)) @ np.abs(step))
        return diff, error


def _cross(loss, v, h, direction, offset):
    """Tangent solve starting at the local quadratic projection of v."""
    move = np.linalg.solve(h, direction)
    start = v - move*((offset + direction @ v)/(direction @ move))
    basis = np.linalg.qr(direction[:, None], mode="complete")[0][:, 1:]
    w, _, _ = loss.minimize(start, basis)
    # Undo equality drift and round the largest coordinate toward feasibility.
    j = int(np.argmax(np.abs(direction)))
    residual = offset + direction @ w
    pad = 16.*_EPS*(abs(offset) + np.abs(direction) @ np.abs(w))
    w[j] -= (residual + pad)/direction[j]
    if offset + direction @ w > 0.:
        raise ArithmeticError("Unresolved feasibility of the boundary point")
    return w


def _local_bounds(loss, v, u, distance, error, upper):
    """Bounds for competitors that can beat the current feasible witness."""
    radius = (error + np.hypot(error, np.sqrt(2.*upper)))*(1.+32.*_EPS)
    span = np.abs(loss.raw + loss.x @ v) + radius*np.linalg.norm(loss.x, axis=1)
    curvature = expit(span)*expit(-span)
    metric = loss.eye + loss.x.T @ (curvature[:, None]*loss.x)
    # metric >= I. A residual bounds the inverse quadratic form even for an
    # inexact solve. This avoids trusting a spuriously small denominator.
    direction = np.linalg.solve(metric, u.T).T
    defect = np.linalg.norm(u - direction @ metric.T, axis=1)
    pad = 128.*_EPS*(1.+np.linalg.norm(np.abs(direction) @ np.abs(metric).T, axis=1))
    denom = (u*direction).sum(axis=1) + defect + pad
    return .5*np.maximum(distance, 0.)**2/denom - error*radius


def _first(loss, offsets, normals):
    v, g, h = loss.minimize(np.zeros(len(loss.scale)), loss.eye)
    optimum = v/loss.scale
    magnitude = np.max(np.abs(normals), axis=1)
    active = np.flatnonzero(magnitude)
    violated = np.flatnonzero((magnitude == 0.) & (offsets <= 0.))
    if not len(active) and not len(violated):
        return Certificate(np.inf, np.inf, None, optimum, None, 0)

    # Scale before whitening to avoid overflow or underflow of a squared normal.
    u = normals[active]/magnitude[active, None]/loss.scale
    length = np.linalg.norm(u, axis=1)
    u /= length[:, None]
    c = offsets[active]/magnitude[active]/length
    distance = c + u @ v
    rounding = 32.*_EPS*(np.abs(c) + np.abs(u) @ np.abs(v))
    error = np.linalg.norm(g) + loss.grad_error(v)
    certain = active[distance + rounding <= -error]
    failures = np.concatenate((violated, certain))
    if len(failures):
        return Certificate(0., 0., optimum.copy(), optimum, int(failures.min()), 0)
    # The optimum may be a tie. A feasible v costs at most its free residual bound.
    feasible = active[distance + rounding <= 0.]
    if len(feasible):
        upper = 0. if not g.any() else .5*error**2
        return Certificate(0., float(upper), optimum.copy(), optimum, int(feasible[0]), 0)

    projected = np.maximum(0., distance - u @ g - rounding - loss.grad_error(v))
    screens = np.maximum(0., .5*((1.-32.*_EPS)*projected**2 - error**2))
    lower = upper = np.inf
    witness = index = local = None
    solved = 0
    for i in np.argsort(screens, kind="stable"):
        if screens[i] > upper:
            break
        if solved and local is None and len(active) > 2:
            local = _local_bounds(loss, v, u, distance-rounding, error, upper)
        # A local bound above upper rules out a cheaper point but need not
        # hold outside the ball, so use it only to skip competitors.
        if local is not None and local[i] > upper:
            continue
        w = _cross(loss, v, h, u[i], c[i])
        solved += 1
        grad, _ = loss.derivatives(w)
        diff, fuzz = loss.difference(v, w)
        slack = c[i] + u[i] @ w
        pad = 32.*_EPS*(abs(c[i]) + np.abs(u[i]) @ np.abs(w))
        multiplier = max(0., slack - u[i] @ grad)
        residual = (np.linalg.norm(grad + multiplier*u[i]) + loss.grad_error(w)
                    + 32.*_EPS*multiplier)
        lo = max(screens[i], diff - fuzz + multiplier*(slack-pad) - .5*residual**2)
        hi = max(0., diff + fuzz + .5*error**2)
        if not np.isfinite([lo, hi]).all() or hi < lo:
            raise ArithmeticError("Inconsistent calibration certificate")
        lower = min(lower, lo)
        j = int(active[i])
        if hi < upper or (hi == upper and j < index):
            upper, witness, index = hi, w/loss.scale, j
    return Certificate(float(lower), float(upper), witness, optimum, index, solved)


def first_boundary(raw, y, x, offset, normal):
    """Minimum excess calibration loss to violate any offset[i]+normal[i]@theta > 0.

    Use a nonempty vector of offsets and a matrix with one normal per row.
    All candidates use the same raw validation predictions and fixed design.
    """
    loss = _Loss(raw, y, x)
    c, a = np.asarray(offset, dtype=float), np.asarray(normal, dtype=float)
    if (c.ndim != 1 or not c.size or a.shape != (len(c), len(loss.scale))
            or not np.isfinite(c).all() or not np.isfinite(a).all()):
        raise ValueError("Expected finite affine contrasts of matching shape")
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            return _first(loss, c, a)
    except FloatingPointError as exc:
        raise ArithmeticError("Calibration problem outside floating-point range") from exc


def boundary(raw, y, x, offset, normal):
    """Excess calibration loss to reach offset + normal @ theta <= 0."""
    return first_boundary(raw, y, x, [offset], [normal])
