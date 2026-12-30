"""Refine a single lattice trajectory and couple its leaf adjustments."""
import numpy as np
from scipy.special import expit
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data

from ..compact_six import CompactBoostSix
from ..consensus_fork import _fields
from ..lattice_paths.integral import _integral, topology
from ..lattice_paths.model import RIDGE, POWER, PRIOR, RATE
from ..lattice_paths.search import accumulate, grow
from ..lattice_paths.table import pack
from ..partition_table import _encode
from ..pathcontrast import path_weights
from ..refit_paths.kernel import refine
from ..refit_paths.model import RefitPathBoost, refit_path, shared_paths
from ..scale_paths.ensemble import Fitter, Path
from .kernel import diagnostics, smooth


MODES = ("axis", "shrink", "lattice", "diagonal", "cube")


def _train(encoded, y, seed, length, neighbors, valid=None):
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
    size = min(24576, len(y)//2)
    losses, trees, best = [], [], 0
    stats, counts, mapped = np.zeros(4), np.zeros(6), 0
    energy = np.zeros(6)
    rate = RATE
    # grow() never reads the anchors in the pure threshold search.
    dummy = np.full((3,8), .5)
    for t in range(length):
        p = expit(f)
        g, h = y-p, np.maximum(p*(1.-p), 1.e-6)
        cols = rng.permutation(active)[:width]
        rows = draw.permutation(len(y))[:size]
        fields, levels, _ = grow(grid, sizes, cols, rows, g[rows], h[rows], RIDGE, dummy, False)
        ids, grad, mass = accumulate(grid, fields, levels, g, h)
        step, part = _integral(grad, mass, *topology(len(fields)), RIDGE, POWER, PRIOR, 2)
        step *= rate*min(1., 4./max(4., abs(step.min()), abs(step.max())))
        anchor = np.clip(step/rate, -4., 4.)
        revised, progress = refine(ids, f, y, anchor, rate, 3, True)
        rollback = revised == rate*anchor
        revised[rollback] = step[rollback]
        corrected = smooth(step, revised, mass, neighbors)
        energy += diagnostics(step, revised, corrected, mass)
        counts += progress
        table = pack(fields, levels, corrected, sizes, coords)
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
                 energy=energy[0], after=energy[1], cost=energy[2],
                 norm=energy[3], kept=energy[4], survived=int(energy[5]))
    if valid is None:
        return (bias, cuts, sizes, trees), stats, mapped, trace
    curve = np.asarray(losses)
    n = int(path_weights([curve], len(target))[0][0])
    return curve, n, trace


def make_paths(bank, specs, mode, paths):
    """Set paths two and four. All five regimes reuse the archived route trainer."""
    if mode not in MODES:
        raise ValueError("Unknown cube mode")
    route = "shrink" if mode == "shrink" else "axis"
    paths[1], first = refit_path(bank, specs[1], route)
    if mode in ("axis", "shrink", "lattice"):
        paths[3], fourth = refit_path(bank, specs[3], "axis" if mode == "axis" else "shrink")
    else:
        neighbors = mode == "cube"
        seed = bank.seed+3
        valid = _encode(bank.x[bank.va], bank.inner[1]), bank.y[bank.va]
        curve, n, inner = _train(bank.inner, bank.y[bank.tr], seed, bank.length, neighbors, valid)
        fit, gates, mapped, full = _train(bank.full, bank.y, seed, n, neighbors)
        paths[3] = Path(curve, n, None, fit, gates, mapped)
        fourth = dict(inner=inner, full=full)
    return dict(route=first, lattice=fourth)


class CubePathBoost(RefitPathBoost):
    """Context path with optional smoothing of fourth-path leaf corrections.

    'axis' and 'shrink' reproduce both controls from 238. 'lattice' refines
    only path four. 'diagonal' damps each correction separately. 'cube'
    also uses the neighboring corrections, before clipping to the segment
    between the original and the accepted proposal.
    """
    def __init__(self, *, n_estimators=768, random_state=0, mode="cube"):
        super().__init__(n_estimators=n_estimators, random_state=random_state, mode=mode)

    def fit(self, X, y, *, validation_indices=None, groups=None):
        if not isinstance(self.mode, str) or self.mode not in MODES:
            raise ValueError("Invalid cube mode")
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
        self.refinement_ = make_paths(bank, specs, self.mode, paths)
        return self._assemble(bank, paths, groups, classes, specs)
