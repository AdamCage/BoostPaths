"""049. Conditional risk of a fixed ridge forecast under diagnostic label noise.

This is an assessment step. Oracle probabilities and the target must not enter
model fitting, feature construction, the choice of penalty or the sealed forecast.
"""
import numpy as np

from . import early_diagnostics as diag


def _weights(features, shift, penalty):
    """Apply the adjoint of ridge_delta to one contrast of raw feature means."""
    n, k = features.shape
    mu, sd = diag._scaled(features, np.full(n, 1. / n))
    z = (features - mu) / sd
    system = z.T @ z + (n * penalty) * np.eye(k)
    weights = z @ np.linalg.solve(system, shift / sd)
    # ridge_delta centers its response. The unpenalized intercept cancels in H-E.
    return weights - weights.mean()


def decompose(features, shift, logits, y, p, target, penalty=.05):
    """Return conditional bias squared, variance and errors for one fixed R.

    features (n, k), logits (n, 2) in M,K order, labels y (n,) and event
    probabilities p (n,) belong to the diagnostic block. shift (k,) is the
    holdout minus test mean before scaling. target is the scalar R under
    expected future losses. Only the diagnostic labels vary, independently
    as Bernoulli(p), conditional on the fitted models and all covariates.
    observed_mse uses the realized diagnostic labels against that same R.
    """
    arrays = tuple(np.asarray(a, dtype=float)
                   for a in (features, shift, logits, y, p, target, penalty))
    features, shift, logits, y, p, target, penalty = arrays
    if features.ndim != 2 or not features.size:
        raise ValueError("Expected a nonempty diagnostic matrix")
    n, k = features.shape
    if (shift.shape != (k,) or logits.shape != (n, 2) or y.shape != (n,)
            or p.shape != (n,) or target.ndim or penalty.ndim):
        raise ValueError("Expected aligned diagnostic inputs, one feature contrast and scalar R and L2")
    if not all(np.isfinite(a).all() for a in arrays) or penalty <= 0.:
        raise ValueError("Expected finite inputs and positive L2")
    if not np.all((y == 0.) | (y == 1.)) or np.any((p < 0.) | (p > 1.)):
        raise ValueError("Expected binary labels and probabilities in [0, 1]")

    w = _weights(features, shift, float(penalty))
    prediction = w @ diag.conditional(logits, y)
    oracle = w @ diag.conditional(logits, p)
    # Each independent label contributes -w_i * (z_Mi - z_Ki) * (y_i - p_i).
    variance = np.sum(np.square(w * (logits[:, 0] - logits[:, 1])) * p * (1. - p))
    squared_bias = (oracle - target) ** 2
    result = dict(prediction=float(prediction), oracle=float(oracle), variance=float(variance),
                  squared_bias=float(squared_bias), expected_mse=float(squared_bias + variance),
                  observed_mse=float((prediction - target) ** 2), weight_norm=float(np.linalg.norm(w)))
    if not np.isfinite(list(result.values())).all():
        raise ArithmeticError("Nonfinite conditional risk")
    return result
