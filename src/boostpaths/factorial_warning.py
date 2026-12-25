"""050. Forecast two changes in Log Loss from historical labels and new X only."""
from hashlib import sha256

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from . import early_diagnostics as diag, factorial_forecast

SHUFFLES = tuple(f"shuffle{i}" for i in range(8))
_FITTED = ("path", "compact", *SHUFFLES, "dispersion", "plugin")
METHODS = (*_FITTED, "zero", "half", "ensemble")


def _features(fits, X, seeds):
    z, base, order, shuffle = diag._matrices(fits, X, seeds)
    # 045 base starts with X, two calibrated logits, then the two standard
    # deviations of raw logits across starts at their selected lengths.
    compact = np.column_stack((X, z))
    k = compact.shape[1]
    dispersion = base[:, k:k+2]
    half_gap = .5 * (z[:, 0] - z[:, 1])

    def interaction(q):
        return np.column_stack((compact, half_gap * (q[:, 1] - q[:, 0])))

    design = dict(path=interaction(order), compact=compact,
                  dispersion=interaction(dispersion), plugin=np.column_stack((diag.quadratic(X), z)))
    for j, name in enumerate(SHUFFLES):
        design[name] = interaction(shuffle[:, :, j])
    return z, base, order, design


def _logistic(X, y):
    """Same objective and scaling as 045. Retain the standardized coefficients."""
    if np.ptp(y) == 0:
        # With one class the free intercept diverges. Use its limiting probability.
        return lambda A: np.full(len(A), y[0]), np.zeros(X.shape[1])
    weights = np.full(len(y), 1. / len(y))
    mu, sd = diag._scaled(X, weights)
    Z = (X - mu) / sd

    def objective(theta):
        b = theta[1:]
        eta = Z @ b + theta[0]
        residual = weights * (expit(eta) - y)
        loss = weights @ (np.logaddexp(0., eta) - y * eta) + .005 * (b @ b)
        return loss, np.r_[residual.sum(), Z.T @ residual + .01 * b]

    fit = minimize(objective, np.zeros(X.shape[1]+1), jac=True, method="L-BFGS-B",
                   options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 500, "maxls": 50})
    if not np.isfinite(fit.x).all() or np.max(np.abs(fit.jac)) > 1e-5:
        raise ArithmeticError("Diagnostic logistic regression did not converge")

    def probability(A):
        return expit(((A - mu) / sd) @ fit.x[1:] + fit.x[0])

    return probability, fit.x[1:]


def _cohort(fits, X, seeds, models):
    z, base, order, design = _features(fits, X, seeds)
    u = z[:, 0]
    softplus = np.logaddexp(0., u)
    means = {}
    for method in _FITTED:
        p = models[method][0](design[method])
        means["R_" + method] = diag.conditional(z, p).mean()
        means["M_" + method] = (softplus - p * u).mean()
    return means, np.r_[base.mean(axis=0), order.mean(axis=0)]


def forecast(fits, validation, future_arrays, seeds):
    """Use M,K in that order. The first unlabeled matrix is the Test reference.

    R is the change in M minus K loss. M is the signed change in M's loss.
    All auxiliary fits use only the diagnostic X and y. Neither future labels
    nor a scenario identifier enter any design, feature scaling or prediction.
    """
    if (len(fits) != 2 or any(len(group) != 8 for group in fits)
            or len(future_arrays) < 2 or len(seeds) != 2):
        raise ValueError("Expected two groups of eight starts, two seeds, Test and a target")
    X = diag.as_features(validation.X)
    y = np.asarray(validation.y, dtype=float)
    if not X.size or y.shape != (len(X),) or not np.isin(y, [0., 1.]).all():
        raise ValueError("Expected aligned binary diagnostic outcomes")
    data = [np.ascontiguousarray(diag.as_features(A), dtype="<f8") for A in future_arrays]
    if any(not A.size or A.shape[1] != X.shape[1] for A in data):
        raise ValueError("Expected nonempty future matrices with the diagnostic feature count")
    z, base, order, design = _features(fits, X, seeds)
    models = {k: _logistic(design[k], y) for k in _FITTED}
    g_coef = float(models["path"][1][-1])

    # Score each distinct matrix independently so batch order cannot alter
    # a reduction, even if a scenario appears twice under different names.
    cache, keys = {}, []
    for A in data:
        key = sha256(A.tobytes()).hexdigest()
        if key not in cache:
            cache[key] = _cohort(fits, A, seeds, models)
        keys.append(key)
    ref, reference_features = cache[keys[0]]
    shifts = np.array([cache[key][1] - reference_features for key in keys[1:]])
    features = np.column_stack((base, order))
    response = diag.conditional(z, y)
    ridge = factorial_forecast.ridge(features, response, shifts, .05)
    strong = factorial_forecast.ridge(features, response, shifts, .5)
    rows = []
    for i, key in enumerate(keys[1:]):
        target = cache[key][0]
        row = dict(test_x=keys[0], target_x=key)
        for prefix in ("R_", "M_"):
            for name in _FITTED:
                field = prefix + name
                row[field] = float(target[field] - ref[field])
            row[prefix + "zero"] = 0.
            row[prefix + "half"] = .5 * row[prefix + "compact"]
            row[prefix + "ensemble"] = .5 * (row[prefix + "compact"] + row[prefix + "plugin"])
        row.update(R_ridge=float(ridge[i]), R_strong=float(strong[i]),
                   g_coef=g_coef, diag_events=int(y.sum()))
        rows.append(row)
    return rows
