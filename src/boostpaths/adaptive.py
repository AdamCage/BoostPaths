"""057. One training-label rule and five controls on the unchanged 056 engine.

The normalized initial Hessian u = 4*k*(n-k)/n**2 is invariant to exchanging
the class names. The gate and amplitude inherit this symmetry. For shared and
quadratic noise, complementing y also requires negating the Gaussian vector
for a pathwise symmetry in exact arithmetic. Its law is unchanged, so there
is no general guarantee of opposite logits under the *same* random seed.
"""
import numpy as np

from . import noise_tree


_KERNEL = {
    "adaptive": "shared",
    "adaptive_independent": "independent",
    "adaptive_uniform": "uniform",
    "adaptive_quadratic": "quadratic",
    "fixed_wide": "shared",
    "fixed_mid": "shared",
}
MODES = tuple(_KERNEL)


def settings(y, mode):
    """Return kernel, epsilon and tau using training labels only.

    Uniform selection uses epsilon and ignores tau. In a one-class training
    sample u is zero and the engine returns the smoothed constant directly.
    """
    labels = np.asarray(y)
    if mode not in MODES:
        raise ValueError(f"Unknown adaptive mode {mode!r}")
    if labels.ndim != 1 or not labels.size or not np.isin(labels, (0, 1)).all():
        raise ValueError("Expected a non-empty vector of binary labels")
    n, k = len(labels), int(np.count_nonzero(labels))
    u = 4*k*(n-k) / (n*n)
    if mode == "fixed_wide":
        u = 1.
    elif mode == "fixed_mid":
        u = .5
    return _KERNEL[mode], .1 + .75*u**2, .25 + .75*u


def _check_bound(run, epsilon):
    """Verify cumulative gain bounds at every requested prefix.

    Each open node with positive best gain offers at least (1-epsilon)
    times that gain. The queue maximizes these unperturbed offers, so the
    same lower bound holds relative to the global best on that state.
    Summing over executed splits preserves the inequality since epsilon is
    fixed throughout training. This checks gains, not held-out risk.
    """
    chosen, local, global_best = run.q_selected, run.q_best, run.queue_q_best
    tol = 1e-12 * np.maximum(1., global_best)
    if (not np.isfinite([chosen, local, global_best]).all()
            or np.any(chosen < (1.-epsilon)*global_best - tol)
            or np.any(chosen > local + tol) or np.any(local > global_best + tol)):
        raise ArithmeticError("Adaptive split gain outside the permitted range")


def fit(prepared, y, mode, seed, steps=(5, 20, 80)):
    """Pass the original seed, training data and prefixes unchanged to noise_tree.fit."""
    kernel, epsilon, tau = settings(y, mode)
    run = noise_tree.fit(prepared, y, kernel, seed, steps, epsilon=epsilon, tau=tau)
    _check_bound(run, epsilon)
    return run
