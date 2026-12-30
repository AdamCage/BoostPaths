"""Six-path CompactBoost for binary classification, as evaluated in experiment 090."""

from numbers import Integral

import numpy as np
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data

from .compact import CompactBoost, CompactPath
from .pathcontrast import path_weights


# Ordered as in experiment 090. The first pair matches the two CompactBoost paths.
# Hybrid corrections, depth, leaf L2 penalty, learning rate, initial search penalty.
_PATHS = (
    (False, 6, 3., .07, .5),
    (True, 4, 6., .07, .5),
    (False, 8, 6., .05, .5),
    (True, 3, 1., .10, .5),
    (True, 5, 12., .04, 2.04),
    (False, 7, 3., .12, .5),
)


class CompactBoostSix(CompactBoost):
    """Combine three tree paths and three hybrid paths on the logit scale.

    Parameters
    ----------
    n_estimators : int, default=768
        Maximum number of iterations per path during validation.
    patience : int, default=50
        End a validation run after this many rounds without improvement.
    random_state : int or None, default=0
        Seed for the automatic validation split and each path.

    Attributes
    ----------
    classes_ : ndarray of shape (2,)
        Ordered class labels. Positive logits favor the second class.
    validation_curves_ : list of six ndarrays
        Per-round validation log losses, before refitting.
    rounds_ : ndarray of shape (6,)
        Validation-selected lengths of the six refitted paths.
    weights_ : ndarray of shape (6,)
        Normalized weights for their logits and reference explanations.
    estimators_ : list of six CompactPath instances
        Paths fitted on all rows supplied to fit.

    Examples
    --------
    >>> import numpy as np
    >>> from sklearn.datasets import make_classification
    >>> X, y = make_classification(n_samples=80, n_features=6, random_state=4)
    >>> model = CompactBoostSix(n_estimators=5).fit(X, y)
    >>> model.predict_proba(X[:2]).shape
    (2, 2)
    >>> baseline, phi = model.explain(X[:2], reference=X[2])
    >>> bool(np.allclose(baseline + phi.sum(axis=1), model.decision_function(X[:2])))
    True
    """

    def __init__(self, *, n_estimators=768, patience=50, random_state=0):
        self.n_estimators = n_estimators
        self.patience = patience
        self.random_state = random_state

    def _path(self, index, length):
        hybrid, depth, l2, rate, penalty = _PATHS[index]
        return CompactPath(n_estimators=length, learning_rate=rate, depth=depth, l2=l2,
                           max_bins=64, penalty=penalty, max_order=4, projection=True,
                           radius=.35, max_gap=16, width=4, dense=False, hybrid=hybrid,
                           pool=False, scale=.5, cost=.25, extra=1., drift=2.2, refine=True,
                           random_state=self.random_state)

    def _split(self, y, validation_indices):
        if validation_indices is None:
            rng = np.random.default_rng(self.random_state)
            parts = []
            for label in (0, 1):
                ids = rng.permutation(np.flatnonzero(y == label))
                parts.append(ids[:min(len(ids) - 1, (len(ids) + 4) // 5)])
            validation_indices = np.sort(np.concatenate(parts))
        val = np.asarray(validation_indices)
        if (val.ndim != 1 or not len(val) or val.dtype.kind not in "iu" or val.min() < 0
                or val.max() >= len(y) or len(np.unique(val)) != len(val)):
            raise ValueError("Invalid validation indices")
        train = np.setdiff1d(np.arange(len(y)), val)
        if len(train) < 4 or len(np.unique(y[train])) != 2:
            raise ValueError("Need at least four training rows with both classes")
        return train, val

    def fit(self, X, y, *, validation_indices=None):
        """Select path lengths and weights, then refit all six paths.

        X must be a finite numeric matrix and y must contain two classes.
        validation_indices optionally gives distinct zero-based row indices
        into X. Supply a suitable split for repeated subjects or temporal data.
        The default samples about 20% within each class, keeping at least one
        training example of each. Validation rows enter the final refits.
        """
        for key in ("n_estimators", "patience"):
            value = getattr(self, key)
            if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        x, target = validate_data(self, X, y, dtype=np.float64, order="C", ensure_min_samples=6)
        check_classification_targets(target)
        classes, target = np.unique(target, return_inverse=True)
        if len(classes) != 2:
            raise ValueError("Only binary classification is supported. Expected exactly two classes.")
        train, val = self._split(target, validation_indices)
        a, b = x[train], target[train]
        valid = x[val], target[val]
        curves = []
        for i in range(len(_PATHS)):
            path = self._path(i, self.n_estimators)
            path.fit(a, b, eval_set=valid, patience=self.patience)
            curves.append(path.validation_loss_)
        rounds, weights = path_weights(curves, len(val))
        fitted = [self._path(i, int(n)).fit(x, target) for i, n in enumerate(rounds)]
        self.classes_ = classes
        self.validation_curves_ = curves
        self.rounds_, self.weights_, self.estimators_ = rounds, weights, fitted
        return self

    def predict(self, X):
        """Return the fitted class label at a probability cutoff of one half."""
        positive = self.decision_function(X) > 0
        return self.classes_[positive.astype(int)]
