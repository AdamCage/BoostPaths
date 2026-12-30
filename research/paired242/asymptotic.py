"""Numerical check of ordered-tuple entropy asymptotics on fixed synthetic logits.

Run directly to write CSV to stdout. No project imports, model fits or data files.
The multiplier convention is exp(-k * multiplier * loss). Entropies use nats.
"""

import csv
from dataclasses import dataclass
import os
import sys

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, gammaln, logsumexp


LENGTHS = tuple(2**i for i in range(10))


@dataclass(frozen=True)
class Design:
    logits: np.ndarray
    labels: np.ndarray
    weights: np.ndarray
    multiplier: float
    ceiling: float

    @property
    def signed(self):
        return (1.-2.*self.labels[:, None])*self.logits

    def loss(self, w):
        return np.logaddexp(0., w @ self.signed.T).mean(axis=-1)

    @property
    def slack(self):
        return self.ceiling - self.loss(np.eye(len(self.weights))).min()


def design(p):
    """Exact interior optimizers (2,1)/3 and (4,2,1)/7.

    At w every signed margin is -log(3), so the loss is log(4/3).
    The centered gradient is -log(w)/2 up to an additive constant.
    The zero-mean row perturbation changes curvature but preserves stationarity.
    """
    if p not in (2, 3):
        raise ValueError("This check uses two or three trajectories")
    w = 2.**np.arange(p-1, -1, -1)
    w /= w.sum()
    v = np.array([.5, -1.]) if p == 2 else np.array([0., 1., -2.])
    a = 2.*(w @ np.log(w)-np.log(w))-np.log(3.)
    signed = a + np.outer([-1., 1., 0., 0.], v)
    y = np.array([0, 1, 1, 0])
    return Design((1-2*y[:, None])*signed, y, w, 2., np.log(4./3.))


@dataclass(frozen=True)
class Reference:
    gap: float
    multiplier_shift: float
    weight_shift: np.ndarray
    gradient: np.ndarray
    normal: np.ndarray
    bound: float

    def tangent(self, shift):
        """Signed displacement along the level set, projecting along Sg."""
        if len(shift) == 2:
            return 0.
        unit = np.array([1., -2., 1.])/np.sqrt(6.)
        return float(unit @ (shift-self.normal*(self.gradient @ shift)))


def limits(case):
    """Evaluate the analytic limits without a finite-k approximation."""
    w, t, a = case.weights, case.multiplier, case.signed
    n, p = a.shape
    prob = expit(a @ w)
    h = prob*(1.-prob)
    g = a.T @ prob/n
    r = a.T @ (h[:, None]*a)/n
    if (case.slack <= 0 or case.loss(np.full(p, 1./p)) <= case.ceiling
            or abs(case.loss(w)-case.ceiling) > 1e-14 or np.ptp(np.log(w)+t*g) > 1e-14):
        raise ValueError("The specified interior optimum violates the KKT conditions")

    # Invert the penalized entropy curvature only in simplex coordinates.
    basis = np.eye(p)[:, :-1]-np.eye(p)[:, -1:]
    precision = basis.T @ (np.diag(1./w)+t*r) @ basis
    s = basis @ np.linalg.solve(precision, basis.T)
    c = np.diag(w)-np.outer(w, w)
    sign, logdet = np.linalg.slogdet(np.eye(p)+t*c @ r)
    if sign != 1:
        raise ArithmeticError("Invalid determinant")
    b = r-t*r @ s @ r
    third = a.T @ (h*(1.-2.*prob)*np.sum((a @ s)*a, axis=1))/n
    correction = -.5*t*(np.diag(b)-2.*b @ w+third)
    denominator = g @ s @ g
    normal = s @ g/denominator
    rate = (g @ s @ correction+.5*np.trace(r @ s))/denominator
    shift = s @ (correction-rate*g)

    # L'' <= A.T @ A/(4n), and t_k <= log(p)/slack by strict feasibility.
    curvature = np.linalg.eigvalsh(a.T @ a)[-1]/(4*n)
    upper = np.log(p)*curvature/(2*case.slack)
    return Reference(.5*logdet, rate, shift, g, normal, upper)


def _types(p, k):
    """Enumerate weak compositions and the log number of ordered realizations."""
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("Positive integer tuple length required")
    if p == 2:
        i = np.arange(k+1)
        counts = np.column_stack((i, k-i))
    elif p == 3:
        i, j = np.triu_indices(k+1)
        counts = np.column_stack((i, j-i, k-j))
    else:
        raise ValueError("Only two or three trajectories supported")
    return counts/k, gammaln(k+1.)-gammaln(counts+1.).sum(axis=1)


@dataclass(frozen=True)
class Finite:
    rate: float
    multiplier: float
    weights: np.ndarray
    expected_loss: float


def finite(case, k):
    """Solve the finite entropy problem by direct summation over all types."""
    p = len(case.weights)
    freq, logmult = _types(p, k)
    delta = case.loss(freq)-case.ceiling

    def residual(t):
        logmass = logmult-k*t*delta
        # The root is unchanged by the common positive normalization.
        return np.exp(logmass-logmass.max()) @ delta

    if residual(0.) <= 0:
        tilt = 0.
    else:
        tilt = brentq(residual, 0., np.log(p)/case.slack, xtol=2e-14, rtol=2e-14)
    logmass = logmult-k*tilt*delta
    logq = logmass-logsumexp(logmass)
    q = np.exp(logq)
    q /= q.sum()
    # Each type represents exp(logmult) equiprobable ordered outcomes.
    rate = q @ (logmult-logq)/k
    return Finite(rate, tilt, q @ freq, float(case.ceiling+q @ delta))


def verify():
    """Return one row per design and tuple length, with the same keys for both."""
    rows = []
    for p in (2, 3):
        case = design(p)
        ref = limits(case)
        entropy = -case.weights @ np.log(case.weights)
        for k in LENGTHS:
            fit = finite(case, k)
            gap = k*(entropy-fit.rate)
            shift = k*(fit.weights-case.weights)
            mult = k*(fit.multiplier-case.multiplier)
            if not (0 <= gap <= ref.bound and abs(fit.expected_loss-case.ceiling) < 1e-12
                    and case.loss(fit.weights) <= case.ceiling+1e-12
                    and 0 < fit.multiplier <= np.log(p)/case.slack):
                raise ArithmeticError(("Finite certificate failed", p, k))
            row = dict(p=p, k=k, scaled_gap=gap, gap_limit=ref.gap,
                       scaled_lambda=mult, lambda_limit=ref.multiplier_shift)
            for i in range(3):
                row[f"scaled_w{i+1}"] = shift[i] if i < p else None
                row[f"w{i+1}_limit"] = ref.weight_shift[i] if i < p else None
            row.update(tangent=ref.tangent(shift), tangent_limit=ref.tangent(ref.weight_shift),
                       jensen_bound=ref.bound)
            rows.append(row)
        if (abs(gap-ref.gap) > .002 or abs(mult-ref.multiplier_shift) > .02
                or np.max(np.abs(shift-ref.weight_shift)) > .002):
            raise ArithmeticError(("Endpoint differs from the asymptotic prediction", p, k))
    return rows


if __name__ == "__main__":
    data = verify()
    writer = csv.DictWriter(sys.stdout, fieldnames=data[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
