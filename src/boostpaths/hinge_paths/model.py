"""An ordinary lattice and a second path with movable paired cutpoints."""
import numpy as np
from scipy.special import expit
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data

from ..compact_six import CompactBoostSix
from ..consensus_fork import _fields
from ..lattice_paths.integral import _integral, topology
from ..lattice_paths.model import RIDGE, POWER, PRIOR, RATE
from ..partition_table import _encode
from ..pathcontrast import path_weights
from ..refit_paths.kernel import refine
from ..refit_paths.model import RefitPathBoost, refit_path, shared_paths
from ..scale_paths.ensemble import Fitter, Path
from .kernel import accumulate, grow
from .pack import pack

# Second-path ablations: geometry, shrinkage rate, large feature pool.
RECIPES = {
    "replica": (0, RATE, False),
    "wide": (0, RATE, True),
    "slow": (0, .10, True),
    "free": (1, .10, True),
    "hinge": (2, .10, True),
}
# Slot 1 and slot 3 respectively. All other paths have identical generators.
PAIRING = {
    "axis": ("route", "axis"),
    "lattice": ("route", "shrink"),
    **{k: (k, "axis") for k in RECIPES},
    "duet": ("hinge", "shrink"),
}
MODES = tuple(PAIRING)


def _train(encoded, y, seed, length, recipe, valid=None):
    """Keep the original proposal, leaf initialization and stopping clocks."""
    grid, cuts, sizes, coords = encoded
    bias = float(np.log((y.sum()+.5)/((1.-y).sum()+.5)))
    f = np.full(len(y), bias)
    if valid is not None:
        z, target = valid
        vf = np.full(len(target), bias)
    active = np.flatnonzero(sizes>1)
    rule, rate, wide = RECIPES[recipe]
    width = (min(64, len(active)) if wide else
             min(24, max(min(6, len(active)), int(np.ceil(.85*len(active))))))
    rng = np.random.default_rng(seed)
    draw = np.random.default_rng([seed, 189])
    size = min(24576, len(y)//2)
    losses, trees, best = [], [], 0
    stats, counts, mapped = np.zeros(4), np.zeros(6), 0
    splits = np.zeros(6)
    for t in range(length):
        p = expit(f)
        g, h = y-p, np.maximum(p*(1.-p), 1.e-6)
        cols = rng.permutation(active)[:width]
        rows = draw.permutation(len(y))[:size]
        fields, levels, other, nums = grow(grid, sizes, cols, rows, g[rows], h[rows], RIDGE, rule)
        splits += nums
        ids, grad, mass = accumulate(grid, fields, levels, other, g, h)
        step, part = _integral(grad, mass, *topology(len(fields)), RIDGE, POWER, PRIOR, 2)
        step *= rate*min(1., 4./max(4., abs(step.min()), abs(step.max())))
        anchor = np.clip(step/rate, -4., 4.)
        revised, progress = refine(ids, f, y, anchor, rate, 3, True)
        rollback = revised == rate*anchor
        step[~rollback] = revised[~rollback]
        counts += progress
        table = pack(fields, levels, other, step, sizes, coords)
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
                 gain=counts[3], saved=counts[4], bound=counts[5],
                 pairs=int(splits[0]), moved=int(splits[1]), distance=int(splits[2]),
                 surplus=splits[3], cost=splits[4], roots=int(splits[5]), width=width)
    if valid is None:
        return (bias, cuts, sizes, trees), stats, mapped, trace
    curve = np.asarray(losses)
    n = int(path_weights([curve], len(target))[0][0])
    return curve, n, trace


def make_path(bank, specs, name):
    """Fit one of the reusable, pre-projection path components."""
    if name == "route":
        return refit_path(bank, specs[1], "axis")
    if name in ("axis", "shrink"):
        return refit_path(bank, specs[3], name)
    seed = bank.seed + 1
    val = _encode(bank.x[bank.va], bank.inner[1]), bank.y[bank.va]
    curve, n, inner = _train(bank.inner, bank.y[bank.tr], seed, bank.length, name, val)
    fit, gates, mapped, full = _train(bank.full, bank.y, seed, n, name)
    return Path(curve, n, None, fit, gates, mapped), dict(inner=inner, full=full)


class HingePathBoost(RefitPathBoost):
    """Six paths with an optional shared displacement of the second cut in a pair.

    In a paired rule the first cut is greedy. The second test uses one
    column on both sides. 'free' allows independent thresholds, 'hinge'
    charges for the offset and 'slow' forces equality. 'wide' and 'replica'
    separately control the learning rate and the number of columns.
    'axis' and 'lattice' reproduce the controls of study 240. 'duet'
    combines 'hinge' with the refined fourth trajectory of 'lattice'.
    """
    def __init__(self, *, n_estimators=768, random_state=0, mode="hinge"):
        super().__init__(n_estimators=n_estimators, random_state=random_state, mode=mode)

    def _finish(self, bank, paths, groups, classes, specs, pieces, copy=False):
        second, fourth = PAIRING[self.mode]
        paths[1], a = pieces[second]
        paths[3], b = pieces[fourth]
        self.refinement_ = dict(route=a, lattice=b)
        result = self._assemble(bank, paths, groups, classes, specs, copy=copy)
        self.path_variants_ = ("context", second, "slot2", fourth, "smooth", "slot5")
        return result

    def fit(self, X, y, *, validation_indices=None, groups=None):
        if not isinstance(self.mode, str) or self.mode not in PAIRING:
            raise ValueError("Invalid hinge mode")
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
        pieces = {name: make_path(bank, specs, name) for name in PAIRING[self.mode]}
        return self._finish(bank, paths, groups, classes, specs, pieces)
