"""045. Estimate a change in relative loss from unlabeled feature arrays.

This module never receives a future Cohort, or a world, outcome or scenario ID.
All pointwise regressions are trained exclusively on mature Validation rows.
"""
from hashlib import sha256
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from . import early_paths


def conditional(logits, probability):
    u, v = logits.T
    return np.logaddexp(0.,u) - np.logaddexp(0.,v) - probability*(u-v)


def _scaled(X, weights):
    mu = weights @ X
    std = np.sqrt(weights @ np.square(X-mu))
    # Numerical residuals on a constant column should not become a signal.
    std[std <= 1e-12] = 1.
    return mu, std


def ridge_delta(features, target, shifts):
    """shifts is the difference of the mean feature vectors H and E."""
    n = len(target)
    mu, sd = _scaled(features, np.full(n, 1./n))
    z = (features-mu)/sd
    beta = np.linalg.solve(z.T@z + .05*n*np.eye(z.shape[1]), z.T@(target-target.mean()))
    # One reduction per cohort. A matrix-vector BLAS kernel may accumulate
    # identical rows in a different order at the end of a batch.
    return np.array([np.sum((row/sd)*beta) for row in shifts])


def logistic(X, y, predict, *, balanced=False):
    if balanced:
        weights = np.where(y>0, .5/y.sum(), .5/(len(y)-y.sum()))
    else:
        weights = np.full(len(y),1./len(y))
    mu, sd = _scaled(X, weights)
    design = (X-mu)/sd

    def obj(theta):
        intercept, coef = theta[0], theta[1:]
        z = design@coef+intercept
        res = weights*(expit(z)-y)
        value = weights@(np.logaddexp(0.,z)-y*z) + .005*(coef@coef)
        return value, np.r_[res.sum(), design.T@res+.01*coef]

    fit = minimize(obj, np.zeros(X.shape[1]+1), jac=True, method="L-BFGS-B",
                   options={"ftol":1e-12, "gtol":1e-8, "maxiter":500, "maxls":50})
    if not np.isfinite(fit.x).all() or np.max(np.abs(fit.jac))>1.e-5:
        raise ArithmeticError("Logistic control did not converge")
    return ((predict-mu)/sd)@fit.x[1:]+fit.x[0]


def quadratic(X):
    i,j = np.triu_indices(X.shape[1])
    return np.column_stack((X, X[:,i]*X[:,j]))


def transport(source, new, losses):
    """Odds on source rows outside the domain classifier's training fold."""
    odds = np.empty(len(source))
    for k in (0,1):
        train = source[1-k::2]
        target = new[1-k::2]
        domain = np.r_[np.zeros(len(train)), np.ones(len(target))]
        odds[k::2] = logistic(np.vstack((train, target)), domain, source[k::2], balanced=True)
    bound = np.log(20)
    weights = np.exp(np.clip(odds, -bound, bound))
    weights /= weights.sum()
    return float(weights@losses), 1./(weights@weights), float(np.mean(np.abs(odds)>bound))


def _matrices(fits, X, seeds):
    logits, dispersion, base, order, shuffled = [], [], [], [], []
    for group, seed in zip(fits, seeds, strict=True):
        model = min(group, key=lambda a:a.val)
        logits.append(model.z(X))
        dispersion.append(np.std([a.z(X,"raw") for a in group], axis=0))
        b, o, r = early_paths.describe(model.model, X, model.trees, seed)
        base.append(b)
        order.append(o)
        shuffled.append(r)
    logit = np.column_stack(logits)
    base = np.column_stack([X, logit, *dispersion, *base])
    return logit, base, np.column_stack(order), np.stack(shuffled,axis=1)


def as_features(X):
    if not isinstance(X, np.ndarray) or X.ndim!=2 or not np.isfinite(X).all():
        raise TypeError("Only a finite feature matrix is accepted")
    return X


def forecast(fits, validation, future_arrays, seeds):
    """Return one sealed prediction per target; position zero is the test reference."""
    if len(fits)!=2 or len(future_arrays)<2:
        raise ValueError("A model pair, a reference and at least one target are required")
    X = as_features(validation.X)
    data = [as_features(block) for block in future_arrays]
    z, base, order, shuffle = _matrices(fits, X, seeds)
    d = conditional(z, validation.y)
    source = quadratic(X)
    # A single fixed mapping for each unique X, irrespective of cohort names.
    result = []
    cache = {}
    for arr in data:
        digest = sha256(np.ascontiguousarray(arr, dtype="<f8").tobytes()).hexdigest()
        if digest not in cache:
            mz, mb, mo, ms = _matrices(fits, arr, seeds)
            target = quadratic(arr)
            p = expit(logistic(np.column_stack((source,z)), validation.y,
                               np.column_stack((target,mz))))
            odds, ess, fraction = transport(source, target, d)
            cache[digest] = (mb.mean(axis=0), mo.mean(axis=0), ms.mean(axis=0),
                             conditional(mz,p).mean(), odds, ess, fraction)
        result.append((digest, *cache[digest]))

    def shift(i):
        return np.array([a[i]-result[0][i] for a in result[1:]])

    db, do, ds, dp, dw = [shift(i) for i in range(1,6)]
    predictions = dict(zero=np.zeros(len(db)), base=ridge_delta(base,d,db),
                       order=ridge_delta(np.column_stack((base,order)),d,np.column_stack((db,do))),
                       weighted=dw, plugin=dp)
    for j in range(8):
        predictions[f"shuffle{j}"] = ridge_delta(
            np.column_stack((base, shuffle[:,:,j])),d,np.column_stack((db,ds[:,:,j])))
    rows = []
    for i, record in enumerate(result[1:]):
        rows.append(dict(test_x=result[0][0], target_x=record[0], test_ess=result[0][6],
                         target_ess=record[6], test_clip=result[0][7], target_clip=record[7],
                         **{k:float(v[i]) for k,v in predictions.items()}))
    return rows
