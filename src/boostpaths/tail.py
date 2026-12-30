"""Validation-weighted mixtures of nested boosting prefixes."""
from numbers import Integral, Real

import numpy as np
from scipy.special import expit, log_softmax, xlogy
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data

from .compact_six import CompactBoostSix
from .retention import agreement, retention, select_rows, smooth
from .tail_tree import train_path

N_PATHS = 6


def _prior(curves):
    lengths = [len(c) for c in curves]
    if not lengths or not all(lengths):
        raise ValueError("Nonempty validation trajectories required")
    parts = []
    for n in lengths:
        p = 1./(20+np.arange(1, n+1))
        parts.append(p/(p.sum()*len(lengths)))
    return np.concatenate(parts)


def solve_prefixes(curves, traces, y, blend, temperature, iterations=48, tolerance=1e-8,
                   *, n_valid=None):
    """Minimize individual/ensemble loss plus relative entropy on the simplex.

    Return the weights, a primal suboptimality certificate for the *untrimmed*
    iterate, and the number of completed updates. Traces are prefix by row.
    """
    prior = _prior(curves)
    y = np.asarray(y, dtype=float)
    n_valid = len(y) if n_valid is None else n_valid
    loss = np.concatenate(curves)*n_valid
    if (not len(y) or len(y) > n_valid or not np.isfinite(loss).all()
            or temperature <= 0 or not 0 <= blend <= 1):
        raise ValueError("Invalid losses, validation data or mixture parameters")
    logits = np.log(prior)
    w = np.exp(log_softmax(logits-loss/temperature))
    if blend == 0:
        return w, 0., 0
    f = np.concatenate(traces, axis=0)
    if f.shape != (len(w), len(y)) or not np.isfinite(f).all():
        raise ValueError("Mismatched prefix matrix")
    score = w @ f
    mixed = blend*(n_valid/len(y))
    for it in range(iterations+1):
        gradient = (1-blend)*loss + mixed*(f @ (expit(score)-y))
        log_s = log_softmax(logits-gradient/temperature)
        gap = max(0., float(temperature*(xlogy(w, w).sum()-w @ log_s)))
        if it == iterations or gap <= tolerance:
            break
        direction = np.exp(log_s)-w
        delta = direction @ f
        q = np.divide(np.tanh(score/2), 2*score, out=np.full_like(score, .25), where=score != 0)
        curvature = float(mixed*((delta*delta) @ q))
        step = 1. if curvature <= gap else gap/curvature
        w = (1-step)*w + step*np.exp(log_s)
        score += step*delta
    return w/w.sum(), gap, it


def factor_prefixes(joint, lengths, coverage=1.):
    """Separate path and conditional stopping mass. Fold late mass onto the cap."""
    if not 0 < coverage <= 1:
        raise ValueError("Invalid coverage")
    parts = np.split(joint, np.cumsum(lengths)[:-1])
    path_weights = np.array([p.sum() for p in parts])
    conditional = []
    for p, mass in zip(parts, path_weights, strict=True):
        if mass <= 0:
            conditional.append(np.ones(1))
            continue
        p = p / mass
        stop = min(len(p), 1+int(np.searchsorted(p.cumsum(), coverage)))
        truncated = p[:stop].copy()
        truncated[-1] += p[stop:].sum()
        conditional.append(truncated/truncated.sum())
    return path_weights/path_weights.sum(), conditional


def collapse(path, mass):
    """Express a distribution over stateless prefixes as one weighted trajectory."""
    if len(mass) != len(path.steps_) or np.any(mass < 0) or not np.isclose(sum(mass), 1.):
        raise ValueError("One probability per fitted step required")
    for step in path.steps_:
        if step.challenger is not None and step.challenger.state != 0:
            raise ValueError("Prefix collapse requires stateless terms")
    tail = mass[::-1].cumsum()[::-1]
    tail[0] = 1.
    for scale, step in zip(tail, path.steps_, strict=True):
        step.tree.values *= scale
        if step.challenger is not None:
            step.challenger.slope *= scale
            step.challenger.offset *= scale
    return path


def _trace_rows(n, large):
    if n <= 4096 or not large:
        return slice(None)
    return np.sort(np.random.default_rng(98041).choice(n, 4096, replace=False))


def _fit(model, index, length, inner_size, x, y, valid=None, trace_rows=None):
    """Keep the same sixth-path family on validation and refit across the size cutoff."""
    path = model._path(index, length)
    focus = model.large and index == 5 and inner_size > 16384
    if focus:
        path.set_params(depth=8, l2=.3, learning_rate=.10)
    return train_path(path, x, y, valid, model.patience, trace_rows=trace_rows,
                      large=focus, importance=.8 if focus else 0.)


def tune(model, x, y, train, val):
    """Collect all observed horizons on a common validation partition."""
    curves, traces = [], []
    a, b = x[train], y[train]
    valid = x[val], y[val]
    keep = _trace_rows(len(val), model.large)
    for i in range(N_PATHS):
        path, trace = _fit(model, i, model.n_estimators, len(train), a, b, valid, keep)
        curves.append(path.validation_loss_)
        traces.append(trace)
    return curves, traces


class TailBoost(CompactBoostSix):
    """Six stateless paths with partial pooling of validation prefix predictions.

    blend trades expected individual log loss against loss of the logit mixture.
    temperature sets the coefficient of KL divergence from a length prior.
    coverage caps conditional refit lengths and moves later mass to the cap.
    disagreement and shrink reduce the variation of tree predictions along
    columns with unstable or small contributions on training rows.
    If large is enabled, the sixth path uses importance sampling and full-row
    leaf estimates above 16,384 inner training rows. The mixture term uses
    up to 4,096 validation rows. All individual losses use full validation.
    """

    def __init__(self, *, blend=.5, temperature=.5, coverage=.99, iterations=48,
                 disagreement=0., shrink=.05, large_shrink="off",
                 independent=False, large=True, n_estimators=768, patience=50, random_state=0):
        self.blend = blend
        self.temperature = temperature
        self.coverage = coverage
        self.iterations = iterations
        self.disagreement = disagreement
        self.shrink = shrink
        self.large_shrink = large_shrink
        self.independent = independent
        self.large = large
        self.n_estimators = n_estimators
        self.patience = patience
        self.random_state = random_state

    def _path(self, index, length):
        path = super()._path(index, length)
        if self.independent and self.random_state is not None:
            path.random_state = int(np.random.SeedSequence([self.random_state, index, 96])
                                    .generate_state(1)[0])
        return path

    def _check(self):
        for name in ("n_estimators", "patience", "iterations"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, Integral) or v < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("temperature", "blend", "coverage", "disagreement", "shrink"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v):
                raise ValueError(f"{name} must be finite")
        if not (0 <= self.blend <= 1 and self.temperature > 0 and 0 < self.coverage <= 1):
            raise ValueError("Require blend in [0,1], positive temperature and coverage in (0,1]")
        if any(not isinstance(v, (bool, np.bool_)) for v in (self.large, self.independent)):
            raise ValueError("Expected boolean switches")
        if self.disagreement < 0 or self.shrink < 0:
            raise ValueError("Feature regularization must be nonnegative")
        if self.large_shrink not in ("constant", "decay", "off"):
            raise ValueError("Unknown large_shrink mode")

    def fit(self, X, y, *, validation_indices=None):
        """Learn prefix weights on a split, then refit and compress stateless paths."""
        self._check()
        x, target = validate_data(self, X, y, dtype=np.float64, order="C", ensure_min_samples=6)
        check_classification_targets(target)
        classes, target = np.unique(target, return_inverse=True)
        if len(classes) != 2:
            raise ValueError("Only binary classification is supported. Expected exactly two classes.")
        train, val = self._split(target, validation_indices)
        curves, traces = tune(self, x, target, train, val)
        subset = _trace_rows(len(val), self.large)
        w, gap, count = solve_prefixes(curves, traces, target[val][subset], self.blend,
                                       self.temperature, self.iterations, n_valid=len(val))
        del traces
        weights, conditional = factor_prefixes(w, list(map(len, curves)), self.coverage)
        models = []
        for i, mass in enumerate(conditional):
            path, _ = _fit(self, i, len(mass), len(train), x, target)
            models.append(collapse(path, mass))
        keep = np.ones(x.shape[1])
        strength = self.shrink
        if self.large and len(train) > 16384:
            if self.large_shrink == "decay":
                strength *= (16384/len(x))**2
            elif self.large_shrink == "off":
                strength = 0.
        if self.disagreement or strength:
            rows = select_rows(x)
            score, signal = agreement(models, rows)
            keep = retention(score, signal, self.disagreement, strength)
            smooth(models, rows, keep)
        self.retention_ = keep
        self.classes_ = classes
        self.validation_curves_ = curves
        self.tail_weights_ = conditional
        self.weights_ = weights
        self.rounds_ = np.array(list(map(len, conditional)))
        self.estimators_ = models
        self.gap_, self.n_iter_ = gap, count
        return self
