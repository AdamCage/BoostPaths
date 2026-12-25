"""Experimental 050 estimators for two existing binary LightGBM scores."""
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np

from . import early_diagnostics as diag, early_paths, factorial_warning
from .temporal_core import predict


@dataclass(frozen=True)
class Score:
    """Raw additive margin with a fixed, externally fitted logistic calibration."""
    model: lgb.Booster
    trees: int
    intercept: float = 0.
    slope: float = 1.

    def __post_init__(self):
        if not isinstance(self.model, lgb.Booster) or self.model.num_model_per_iteration() != 1:
            raise ValueError("Expected a single-output LightGBM Booster")
        if (not isinstance(self.trees, (int, np.integer)) or self.trees < 1
                or self.trees > self.model.num_trees()):
            raise ValueError("Expected an available prefix length")
        if not np.isfinite([self.intercept, self.slope]).all() or self.slope <= 0.:
            raise ValueError("Invalid logistic calibration")

    def design(self, x):
        if self.model.num_feature() != x.shape[1]:
            raise ValueError("Model and matrix widths differ")
        logit = self.intercept + self.slope * predict(self.model, x, self.trees)
        # Only the observed order is used. It is independent of the permutation seed.
        _, order, _ = early_paths.describe(self.model, x, self.trees, 0)
        return logit, order[:, 0]


def forecast_change(main, comparator, diagnostic_x, diagnostic_y, reference_x, current_x,
                    *, include_quadratic=False):
    """Report signed changes in main and relative log loss without new labels.

    Reference and current arrays are unlabeled snapshots. Use the same feature
    order as both models, no hidden offsets and an independent mature diagnostic
    sample. The optional quadratic fit uses O(rows * features**2) memory.
    """
    blocks = [np.ascontiguousarray(diag.as_features(x), dtype=float)
              for x in (diagnostic_x, reference_x, current_x)]
    if not all(x.size and x.shape[1] == blocks[0].shape[1] for x in blocks):
        raise ValueError("Expected nonempty aligned input matrices")
    y = np.asarray(diagnostic_y, float)
    if y.shape != (len(blocks[0]),) or not np.isin(y, (0, 1)).all():
        raise ValueError("Expected one binary diagnostic label per row")

    def features(x):
        u, q_m = main.design(x)
        v, q_k = comparator.design(x)
        z = np.column_stack((u, v))
        compact = np.column_stack((x, z))
        result = dict(compact=compact, path=np.column_stack((compact, .5*(u-v)*(q_k-q_m))))
        if include_quadratic:
            result["plugin"] = np.column_stack((diag.quadratic(x), z))
        return z, result

    _, training = features(blocks[0])
    models = {k: factorial_warning._logistic(x, y)[0] for k, x in training.items()}

    def losses(x):
        z, design = features(x)
        out = {}
        for name, estimate in models.items():
            p = estimate(design[name])
            main_loss = (np.logaddexp(0., z[:, 0]) - z[:, 0] * p).mean()
            relative_loss = diag.conditional(z, p).mean()
            out[name] = np.array([main_loss, relative_loss])
        return out

    before, after = losses(blocks[1]), losses(blocks[2])
    changes = {name: after[name] - before[name] for name in training}
    if include_quadratic:
        changes["ensemble"] = .5 * (changes["compact"] + changes["plugin"])
    return {name: dict(delta_main=float(a), delta_relative=float(b))
            for name, (a, b) in changes.items()}
