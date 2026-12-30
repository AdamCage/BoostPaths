"""An internal hedge against inappropriate pruning, at the same six-path budget."""
from numbers import Integral

import numpy as np
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data

from .compact_six import CompactBoostSix
from .consensus_fork import _fields
from .contrast_kernel import bin_columns
from .fork_table import coordinates
from .ladder_fork import settings
from .partition_table import _encode
from .pathcontrast import path_weights
from .regularized_subtree import stabilize, tuning
from .subtree import SubtreeBoost, _path


PROFILES = {
    # Ordinary axis and mixed paths coexist at both short and long horizons.
    "mixed": (0., .5, 0., 1., .5, 0.),
    "plain": (0.,)*6,
    "half": (.5,)*6,
    "nested": (1.,)*6,
}


def schedule_for(schedule, n):
    if schedule == "adaptive":
        return "half" if n <= 4096 else "mixed"
    return schedule


class MixedSubtreeBoost(SubtreeBoost):
    """Six paired search/refit trajectories. Zero power denotes original leaf fitting.

    Each candidate branching map is generated independently within its own
    trajectory. Only validation losses determine the convex path weights.
    The adaptive schedule uses strong pruning through 4096 training rows.
    Larger samples retain three unpruned trajectories.
    """
    def __init__(self, *, n_estimators=768, random_state=0, schedule="adaptive", allowance=1.5, threshold=.65):
        super().__init__(n_estimators=n_estimators, random_state=random_state)
        self.schedule = schedule
        self.allowance = allowance
        self.threshold = threshold

    def fit(self, X, y, *, validation_indices=None, groups=None):
        for name in ("n_estimators", "random_state"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, Integral) or v < int(name == "n_estimators"):
                raise ValueError("Invalid "+name)
        if not isinstance(self.schedule, str) or self.schedule not in (*PROFILES, "adaptive"):
            raise ValueError("Invalid pruning schedule")
        tuning(1, 1, self.slack, self.allowance, self.threshold)
        x, y = validate_data(self, X, y, dtype=np.float64, order="C", ensure_min_samples=6)
        check_classification_targets(y)
        classes, y = np.unique(y, return_inverse=True)
        if len(classes) != 2:
            raise ValueError("Expected binary labels")
        g = _fields(groups, x.shape[1])
        tr, va = CompactBoostSix(random_state=self.random_state)._split(y, validation_indices)
        paths = settings("ladder")
        self.schedule_ = schedule_for(self.schedule, len(y))
        powers = PROFILES[self.schedule_]
        opts = [SubtreeBoost(pruning="nested", power=p) if p else SubtreeBoost(pruning="none") for p in powers]

        def run(rows, lengths, tune):
            grid, cuts = bin_columns(x[rows], self.max_bins)
            sizes = np.array([len(c)+1 for c in cuts])
            coords = coordinates(sizes)
            valid = (_encode(x[va], cuts), y[va]) if tune else None
            result = []
            for i, (params, length, opt) in enumerate(zip(paths, lengths, opts, strict=True)):
                b, trees, curve, stats = _path(grid, sizes, coords, y[rows], self.random_state+i,
                                               int(length), params, opt, valid)
                result.append(curve if tune else ((b, cuts, sizes, trees), stats))
            return result

        curves = run(tr, [self.n_estimators]*6, True)
        rounds, _ = path_weights(curves, len(va))
        losses = np.array([c[n-1] for c, n in zip(curves, rounds, strict=True)])
        fits = run(slice(None), rounds, False)
        self.estimators_ = [item[0] for item in fits]
        self.pruning_stats_ = np.stack([item[1] for item in fits])
        self.classes_, self.center_ = classes, x.mean(axis=0)
        self.rounds_, self.validation_loss_, self.validation_curves_ = rounds, losses, curves
        self.powers_ = np.asarray(powers)
        for key in ("field_retention_", "field_energy_", "field_scatter_", "rms_shift_", "mean_drift_"):
            self.__dict__.pop(key, None)
        return stabilize(self, x, len(va), g, self.allowance, self.threshold)
