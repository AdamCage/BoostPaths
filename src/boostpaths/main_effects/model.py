"""Fit the fifth ScalePathBoost path from an additive, table-encoded margin."""

import numpy as np
from scipy.special import expit
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data

from ..compact_six import CompactBoostSix
from ..consensus_fork import _fields
from ..fork_table import ForkTable
from ..partition_table import _encode
from ..pathcontrast import path_weights
from ..route_profiles import SHARED
from ..scale_paths.ensemble import Fitter, Path, ScalePathBoost
from ..scale_paths.trajectory import _step, predict
from .smooth import fit_start


def _effect_table(column, values, coords):
    """Address bin k as the mixed-radix digits of k, using one physical field."""
    size = len(values)
    if not 1 <= size <= 256:
        raise ValueError("Expected 1 to 256 bins")
    # Each node of a compiled ForkTable has at most eight branches.
    # For 96 bins the radices are (2, 6, 8). Empty suffix leaves stay zero.
    fanout = []
    remaining = size
    width, nodes = 1, 0
    for suffix in (64, 8, 1):
        if remaining > suffix:
            radix = (remaining + suffix - 1) // suffix
            fanout.append(radix)
            remaining = (remaining + radix - 1) // radix
            nodes += width
            width *= radix
    leaves = np.zeros(width)
    leaves[:size] = values
    tests = np.zeros((nodes, 5), np.int32)
    tests[:, 0], tests[:, 1] = 1, column
    routes = np.zeros((nodes, max(31, size)), np.uint8)
    offset, parents = 0, 1
    bins = np.arange(size)
    for radix in fanout:
        width //= radix
        routes[offset:offset+parents, :size] = (bins // width) % radix
        offset += parents
        parents *= radix
    fields = np.array([column] if nodes else [], np.int64)
    return ForkTable(tests, routes, np.asarray(fanout, np.int64), leaves, fields, coords)


def _tables(encoded, effects):
    _, _, sizes, coords = encoded
    result = []
    for j, (size, values) in enumerate(zip(sizes, effects, strict=True)):
        if values.shape != (size,) or not np.isfinite(values).all():
            raise ValueError("Invalid binned main effect")
        if np.any(values):
            result.append(_effect_table(j, values, coords))
    return result


def _train(encoded, y, seed, length, spec, mode, valid=None):
    """Use the ordinary slot-4 sampling and stopping clock after the prefix."""
    grid, cuts, sizes, coords = encoded
    bias, effects, trace = fit_start(encoded, y, mode)
    tables = _tables(encoded, effects)
    initial = len(tables)
    fit = (bias, cuts, sizes, tables)
    f = predict(fit, grid)
    if valid is not None:
        z, target = valid
        vf = predict(fit, z)
        start_loss = float(np.mean(np.logaddexp(0., vf) - target * vf))

    active = np.flatnonzero(sizes > 1)
    width = min(24, max(min(6, len(active)), int(np.ceil(.85 * len(active)))))
    rng = np.random.default_rng(seed)
    draw = np.random.default_rng([seed, 189])
    rows = np.arange(len(y))
    size = min(24576, int(spec.draws * len(y)))
    losses, best = [], 0
    stats = np.zeros(4)
    for t in range(length):
        p = expit(f)
        g, h = y - p, np.maximum(p * (1. - p), 1.e-6)
        cols = rng.permutation(active)[:width]
        a = draw.permutation(len(y))[:size]
        # This axis path always uses the canonical coordinates.
        table, ids, part = _step(grid, sizes, coords, f, y, g, h, cols, a, rows,
                                 [seed, t, 165], spec, 0.)
        stats += part
        f += table.values[ids]
        if valid is None:
            tables.append(table)
        else:
            vf += table.predict(z, sizes)
            losses.append(np.mean(np.logaddexp(0., vf) - target * vf))
            if losses[-1] < losses[best]:
                best = t
            if t - best >= 50:
                break
    if valid is None:
        return fit, stats, trace, initial
    curve = np.asarray(losses)
    n = int(path_weights([curve], len(target))[0][0])
    return curve, n, trace, initial, start_loss


def started_path(bank, spec, mode):
    """Fit slot 4 for entropy weighting, with separate inner and full starts."""
    if spec.slot != 4 or spec.bins != bank.bins or SHARED[4].fraction != 0.:
        raise ValueError("Expected the fifth axis path on the common grid")
    if not isinstance(mode, str) or mode not in ("plain", "ridge", "smooth"):
        raise ValueError("Unknown main-effect start")
    seed = bank.seed + 4
    valid = _encode(bank.x[bank.va], bank.inner[1]), bank.y[bank.va]
    curve, n, inner, count, start_loss = _train(bank.inner, bank.y[bank.tr], seed,
                                                bank.length, spec, mode, valid)
    fit, stats, full, tables = _train(bank.full, bank.y, seed, n, spec, mode)
    trace = dict(inner=inner, full=full, inner_tables=count, tables=tables, start_loss=start_loss)
    return Path(curve, n, None, fit, stats, 0), trace


class MainEffectBoost(ScalePathBoost):
    """Start one of six paths with per-column effects on the fitted bin grid.

    rounds_ counts boosting steps. The first start_["tables"] tables on path 4
    encode the additional starting margin. Both the prefix and residual tables
    participate in the final grouped projection and single-reference game.
    """

    def __init__(self, *, n_estimators=768, random_state=0, mode="smooth"):
        super().__init__(n_estimators=n_estimators, random_state=random_state)
        self.mode = mode

    def fit(self, X, y, *, validation_indices=None, groups=None):
        specs = self._specs()
        x, y = validate_data(self, X, y, dtype=np.float64, order="C", ensure_min_samples=6)
        check_classification_targets(y)
        classes, y = np.unique(y, return_inverse=True)
        if len(classes) != 2:
            raise ValueError("Only binary classification is supported. Expected exactly two classes.")
        groups = _fields(groups, x.shape[1])
        tr, va = CompactBoostSix(random_state=self.random_state)._split(y, validation_indices)
        bank = Fitter(x, y, tr, va, self.random_state, self.n_estimators, specs[0].bins)
        path, trace = started_path(bank, specs[4], self.mode)
        paths = [path if i == 4 else bank.path(spec, i, False) for i, spec in enumerate(specs)]
        bank.assemble(self, paths, groups, classes, specs)
        self.start_ = trace
        return self
