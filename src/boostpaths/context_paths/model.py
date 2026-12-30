"""An axis or 4x4 binary context with separately learned descendant tests."""
import numpy as np
from scipy.special import expit
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data

from ..compact_six import CompactBoostSix
from ..consensus_fork import _fields
from ..lattice_paths.integral import _integral, topology
from ..lattice_paths.model import RIDGE, POWER, PRIOR, RATE, _train as global_train, lattice_path
from ..lattice_paths.table import pack
from ..main_effects import MainEffectBoost, started_path
from ..partition_table import _encode
from ..pathcontrast import path_weights
from ..scale_paths.ensemble import Fitter, Path
from .gate import gate
from .kernel import combine, histogram, thresholds
from .pack import pack_branch


MODES = ("global", "shared", "axis", "joint")


def _step(grid, sizes, coords, cols, rows, check, g, h, mode, trace):
    kind, j, k, route, ids, offered, won, _ = gate(
        grid, sizes, coords, cols, rows, check, g, h, RIDGE, mode=="joint")
    trace["offered"] += offered
    trace["won"] += int(won)
    if kind == 0:
        trace["constant"] += 1
        empty = np.empty(0, np.int64)
        val = RATE*np.clip(POWER*g.sum()/(RIDGE+POWER*h.sum()), -4., 4.)
        return [pack(empty, empty, [val], sizes, coords)], np.full(len(g), val), np.zeros(8)

    trace["pair" if kind==2 else "axis"] += 1
    if kind == 2:
        # Coarse grid coordinates must remain unchanged in both stored tables.
        cols = cols[(cols!=j) & (cols!=k)]
    if mode == "shared":
        tail = thresholds(grid, sizes, cols, rows, ids[rows], 2, g, h, RIDGE, 5)
    branches, evidence = [], []
    for side in range(2):
        if mode != "shared":
            subset = rows[ids[rows]==side]
            tail = thresholds(grid, sizes, cols, subset, np.zeros(len(subset), np.int64),
                              1, g, h, RIDGE, 6-kind)
        fields, cuts = tail
        ix = np.flatnonzero(ids==side)
        addr, grad, mass = histogram(grid, fields, cuts, ix, g, h)
        mean, part = _integral(grad, mass, *topology(len(fields)), RIDGE, POWER, PRIOR, 2)
        evidence.append((grad.sum(), mass.sum(), mean, part))
        branches.append((fields, cuts, ix, addr))
        trace["bits"] += len(fields)
    a, b, stats = combine(*evidence, kind==2, RIDGE, POWER, PRIOR)
    scale = RATE*min(1., 4./max(4., np.abs(a).max(), np.abs(b).max()))
    tables, inc = [], np.empty(len(g))
    for side, values in enumerate((a, b)):
        fields, cuts, ix, addr = branches[side]
        values *= scale
        inc[ix] = values[addr]
        tables.append(pack_branch(kind, j, k, route, side, fields, cuts, values, sizes, coords))
    trace["distinct"] += int(set(branches[0][0]) != set(branches[1][0]))
    trace["wide"] += int(len(set(tables[0].fields) | set(tables[1].fields)) > 6)
    trace["mapped"] += int(any(t.coords is not coords for t in tables))
    return tables, inc, stats


def _train(encoded, y, seed, length, mode, valid=None):
    if mode == "global":
        return global_train(encoded, y, seed, length, "pure", valid)
    grid, cuts, sizes, coords = encoded
    bias = float(np.log((y.sum()+.5)/((1.-y).sum()+.5)))
    f = np.full(len(y), bias)
    if valid is not None:
        z, target = valid
        vf = np.full(len(target), bias)
    active = np.flatnonzero(sizes>1)
    width = min(24, max(min(6, len(active)), int(np.ceil(.85*len(active)))))
    rng = np.random.default_rng(seed)
    draw = np.random.default_rng([seed, 189])
    size = min(24576, len(y)//2)
    losses, trees, best = [], [], 0
    stats = np.zeros(8)
    trace = dict(tables=0, axis=0, pair=0, constant=0, offered=0, won=0,
                 distinct=0, wide=0, bits=0, mapped=0)
    for t in range(length):
        p = expit(f)
        g, h = y-p, np.maximum(p*(1.-p), 1.e-6)
        cols = rng.permutation(active)[:width]
        order = draw.permutation(len(y))
        tables, inc, part = _step(grid, sizes, coords, cols, order[:size], order[size:2*size],
                                  g, h, mode, trace)
        f += inc
        stats += part
        trace["tables"] += len(tables)
        if valid is None:
            trees.extend(tables)
        else:
            vf += sum(table.predict(z, sizes) for table in tables)
            losses.append(np.mean(np.logaddexp(0., vf)-target*vf))
            if losses[-1] < losses[best]:
                best = t
            if t-best >= 50:
                break
    trace.update(n=t+1, splits=stats[1], evidence=stats[3], pairs=stats[4],
                 root=stats[5], root_pair=stats[6], continued=stats[7])
    if valid is None:
        return (bias, cuts, sizes, trees), stats[:4].copy(), trace
    curve = np.asarray(losses)
    n = int(path_weights([curve], len(target))[0][0])
    return curve, n, trace


def context_path(bank, mode):
    if not isinstance(mode, str) or mode not in MODES:
        raise ValueError("Invalid context mode")
    valid = _encode(bank.x[bank.va], bank.inner[1]), bank.y[bank.va]
    curve, n, inner = _train(bank.inner, bank.y[bank.tr], bank.seed, bank.length, mode, valid)
    fit, gates, full = _train(bank.full, bank.y, bank.seed, n, mode)
    return Path(curve, n, None, fit, gates, full["mapped"]), dict(inner=inner, full=full)


def restore_masks(tables):
    """Move any post-projection constant on an inactive side to its active twin."""
    i = 0
    while i < len(tables):
        a = tables[i].values
        if len(a) == 1:
            i += 1
            continue
        b = tables[i+1].values
        a[:len(a)//2] += b[0]
        b[len(b)//2:] += a[len(a)//2]
        a[len(a)//2:] = 0.
        b[:len(b)//2] = 0.
        i += 2


class ContextPathBoost(MainEffectBoost):
    """Replace path zero with locally integrated trees on one or two dictionaries.

    'global' repeats the flexible-order path with a different seed. 'shared'
    fixes an axis root and shares all later tests. 'axis' searches below it
    separately. 'joint' lets a learned 4x4 partition challenge the axis root.
    A nonconstant local step uses two tables, each with at most six fields.
    """
    def __init__(self, *, n_estimators=768, random_state=0, mode="joint"):
        super().__init__(n_estimators=n_estimators, random_state=random_state, mode=mode)
        self.max_fields = 6

    def _assemble(self, bank, paths, groups, classes, specs, copy=False):
        bank.assemble(self, paths, groups, classes, specs, copy=copy)
        if self.mode != "global":
            restore_masks(self.estimators_[0][3])
        return self

    def fit(self, X, y, *, validation_indices=None, groups=None):
        specs = self._specs()
        x, y = validate_data(self, X, y, dtype=np.float64, order="C", ensure_min_samples=6)
        check_classification_targets(y)
        classes, y = np.unique(y, return_inverse=True)
        if len(classes) != 2:
            raise ValueError("Only binary classification is supported. Expected exactly two classes.")
        groups = _fields(groups, x.shape[1])
        tr, va = CompactBoostSix(random_state=self.random_state)._split(y, validation_indices)
        bank = Fitter(x, y, tr, va, self.random_state, self.n_estimators)
        local, self.context_ = context_path(bank, self.mode)
        lattice, self.lattice_ = lattice_path(bank, "pure")
        start, self.start_ = started_path(bank, specs[4], "smooth")
        special = {0:local, 3:lattice, 4:start}
        paths = [special[i] if i in special else bank.path(spec, i, False)
                 for i, spec in enumerate(specs)]
        return self._assemble(bank, paths, groups, classes, specs)
