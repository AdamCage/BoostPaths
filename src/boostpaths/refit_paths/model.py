"""Two anchored Newton paths in the six-path axis-context classifier."""
import numpy as np
from scipy.special import expit
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data

from ..compact_six import CompactBoostSix
from ..consensus_fork import _fields
from ..context_paths.model import ContextPathBoost, context_path
from ..ladder_fork import settings
from ..lattice_paths.integral import _integral, topology
from ..lattice_paths.model import RIDGE, POWER, PRIOR, RATE
from ..lattice_paths.search import accumulate, grow
from ..lattice_paths.table import pack
from ..main_effects import started_path
from ..partition_table import _encode
from ..pathcontrast import path_weights
from ..route_alignment import align
from ..route_profiles import SHARED
from ..scale_paths.ensemble import Fitter, Path
from ..scale_paths.trajectory import _step
from .kernel import refine


MODES = ("axis", "faster", "once", "triple", "shrink")
SLOTS = {"route": 1, "lattice": 3}


def _train(encoded, y, seed, length, spec, mode, valid=None):
    """Keep the original proposal, leaf initialization and stopping clocks."""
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
    all_rows = np.arange(len(y))
    size = min(24576, len(y)//2)
    losses, trees, best = [], [], 0
    stats, counts, mapped = np.zeros(4), np.zeros(6), 0
    rule = SHARED[spec.slot]
    _, ridge, rate, *_ = settings("ladder")[spec.slot]
    if spec.slot == 3:
        rate = RATE
    # grow() never reads the anchors in the pure threshold search.
    dummy = np.full((3,8), .5)
    for t in range(length):
        p = expit(f)
        g, h = y-p, np.maximum(p*(1.-p), 1.e-6)
        cols = rng.permutation(active)[:width]
        rows = draw.permutation(len(y))[:size]
        if spec.slot == 3:
            fields, levels, _ = grow(grid, sizes, cols, rows, g[rows], h[rows], RIDGE, dummy, False)
            ids, grad, mass = accumulate(grid, fields, levels, g, h)
            step, part = _integral(grad, mass, *topology(len(fields)), RIDGE, POWER, PRIOR, 2)
            step *= rate*min(1., 4./max(4., abs(step.min()), abs(step.max())))
            table = pack(fields, levels, step, sizes, coords)
        else:
            fraction = rule.fraction if t%rule.period==0 else 0.
            adapted = (align(grid, sizes, coords, cols, rows, g, h, ridge, "refine")
                       if fraction else coords)
            table, ids, part = _step(grid, sizes, adapted, f, y, g, h, cols, rows, all_rows,
                                      [seed, t, 165], spec, fraction)
        if mode == "faster":
            table.values *= 2.
        elif mode != "axis":
            anchor = np.clip(table.values/rate, -4., 4.)
            revised, progress = refine(ids, f, y, anchor, rate, 1 if mode=="once" else 3,
                                        mode=="shrink")
            # Retain exact original bits on empty addresses and on rollback.
            changed = revised != rate*anchor
            table.values[changed] = revised[changed]
            counts += progress
        stats += part[:4]
        mapped += int(table.coords is not coords)
        f += table.values[ids]
        if valid is None:
            trees.append(table)
        else:
            vf += table.predict(z, sizes)
            losses.append(np.mean(np.logaddexp(0., vf)-target*vf))
            if losses[-1] < losses[best]:
                best = t
            if t-best >= 50:
                break
    trace = dict(n=t+1, occupied=int(counts[0]), accepted=int(counts[1]), mass=counts[2],
                 gain=counts[3], saved=counts[4], bound=counts[5])
    if valid is None:
        return (bias, cuts, sizes, trees), stats, mapped, trace
    curve = np.asarray(losses)
    n = int(path_weights([curve], len(target))[0][0])
    return curve, n, trace


def refit_path(bank, spec, mode):
    if spec.slot not in SLOTS.values() or mode not in MODES:
        raise ValueError("Invalid path or refit mode")
    seed = bank.seed + spec.slot
    valid = _encode(bank.x[bank.va], bank.inner[1]), bank.y[bank.va]
    curve, n, inner = _train(bank.inner, bank.y[bank.tr], seed, bank.length, spec, mode, valid)
    fit, gates, mapped, full = _train(bank.full, bank.y, seed, n, spec, mode)
    return Path(curve, n, None, fit, gates, mapped), dict(inner=inner, full=full)


def shared_paths(bank, specs):
    paths = [bank.path(specs[i], i, False) if i in (2, 5) else None for i in range(6)]
    paths[0], context = context_path(bank, "axis")
    paths[4], start = started_path(bank, specs[4], "smooth")
    return paths, context, start


class RefitPathBoost(ContextPathBoost):
    """Refine the leaves of two paths without adding splits or lookup tables.

    'axis' reproduces the axis-root model from study 237. 'faster' doubles
    the learning rates for the two paths. 'once' and 'triple' refine the
    unscaled leaf value around the original anchor. 'shrink' attenuates
    each three-step correction with a local likelihood-based weight.
    """
    def __init__(self, *, n_estimators=768, random_state=0, mode="shrink"):
        super().__init__(n_estimators=n_estimators, random_state=random_state, mode=mode)

    def fit(self, X, y, *, validation_indices=None, groups=None):
        if not isinstance(self.mode, str) or self.mode not in MODES:
            raise ValueError("Invalid refit mode")
        specs = self._specs()
        x, y = validate_data(self, X, y, dtype=np.float64, order="C", ensure_min_samples=6)
        check_classification_targets(y)
        classes, y = np.unique(y, return_inverse=True)
        if len(classes) != 2:
            raise ValueError("Only binary classification is supported. Expected exactly two classes.")
        groups = _fields(groups, x.shape[1])
        tr, va = CompactBoostSix(random_state=self.random_state)._split(y, validation_indices)
        bank = Fitter(x, y, tr, va, self.random_state, self.n_estimators)
        paths, self.context_, self.start_ = shared_paths(bank, specs)
        self.refinement_ = {}
        for name, pos in SLOTS.items():
            paths[pos], self.refinement_[name] = refit_path(bank, specs[pos], self.mode)
        return self._assemble(bank, paths, groups, classes, specs)
