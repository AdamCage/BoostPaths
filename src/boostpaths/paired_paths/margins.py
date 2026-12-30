"""Recover selected validation margins without fitting a path twice."""

import numpy as np
from scipy.special import expit

from ..context_paths import model as context
from ..hinge_paths import model as hinge
from ..ladder_fork import settings
from ..lattice_paths import model as lattice
from ..lattice_paths.model import RIDGE, POWER, PRIOR, RATE
from ..main_effects import model as start
from ..partition_table import _encode
from ..pathcontrast import path_weights
from ..refit_paths import model as refit
from ..route_alignment import align
from ..route_profiles import SHARED
from ..scale_paths import trajectory
from ..scale_paths.ensemble import Path


def _record(history, tables, z, vf):
    """Keep the cheaper of dense increments and leaf lookups, one path at a time."""
    updates = []
    size = 0
    increment = 0
    for table in tables:
        ids = table.indices(z)
        values = table.values
        increment = increment + values[ids]
        dtype = np.min_scalar_type(len(values)-1)
        size += len(ids)*dtype.itemsize + values.nbytes
        if size < vf.nbytes:
            updates.append((ids.astype(dtype), values))
    # Context trees add both sides together before adding to the running score.
    vf += increment
    history.append(updates if size < vf.nbytes else increment)


def _selected(history, initial, n):
    for change in history[:n]:
        if isinstance(change, list):
            change = sum(values[ids] for ids, values in change)
        initial += change
    return initial


def _lattice_step(grid, sizes, coords, cols, rows, g, h, f, y, name, counts, splits):
    if name in hinge.RECIPES:
        rule, rate, _ = hinge.RECIPES[name]
        fields, cuts, other, nums = hinge.grow(grid, sizes, cols, rows, g[rows], h[rows], RIDGE, rule)
        splits += nums
        ids, grad, mass = hinge.accumulate(grid, fields, cuts, other, g, h)
    else:
        rate = RATE
        fields, cuts, _ = lattice.grow(grid, sizes, cols, rows, g[rows], h[rows],
                                       RIDGE, np.full((3, 8), .5), False)
        ids, grad, mass = lattice.accumulate(grid, fields, cuts, g, h)
        other = cuts
    step, _ = hinge._integral(grad, mass, *hinge.topology(len(fields)), RIDGE, POWER, PRIOR, 2)
    step *= rate*min(1., 4./max(4., abs(step.min()), abs(step.max())))
    if name != "axis":
        anchor = np.clip(step/rate, -4., 4.)
        revised, progress = refit.refine(ids, f, y, anchor, rate, 3, True)
        changed = revised != rate*anchor
        step[changed] = revised[changed]
        counts += progress
    return hinge.pack(fields, cuts, other, step, sizes, coords), ids


def _inner(encoded, y, z, target, seed, length, spec, name):
    """Mirror the selection clocks of 241, using the original step kernels."""
    grid, cuts, sizes, coords = encoded
    bias = float(np.log((y.sum()+.5)/((1.-y).sum()+.5)))
    trace = None
    if name == "smooth":
        bias, effects, info = start.fit_start(encoded, y, name)
        prefix = start._tables(encoded, effects)
        initial = bias, cuts, sizes, prefix
        f, vf = trajectory.predict(initial, grid), trajectory.predict(initial, z)
        trace = dict(inner=info, inner_tables=len(prefix),
                     start_loss=float(np.mean(np.logaddexp(0., vf)-target*vf)))
    else:
        f, vf = np.full(len(y), bias), np.full(len(target), bias)
    if name == "context":
        trace = dict(tables=0, axis=0, pair=0, constant=0, offered=0, won=0,
                     distinct=0, wide=0, bits=0, mapped=0)
        stats = np.zeros(8)

    active = np.flatnonzero(sizes > 1)
    width = min(24, max(min(6, len(active)), int(np.ceil(.85*len(active)))))
    if name in hinge.RECIPES and hinge.RECIPES[name][2]:
        width = min(64, len(active))
    rng = np.random.default_rng(seed)
    draw = np.random.default_rng([seed, 189])
    all_rows = np.arange(len(y))
    size = min(24576, int(spec.draws*len(y)) if name in ("smooth", "slot2", "slot5") else len(y)//2)
    rule = SHARED[spec.slot]
    counts, splits = np.zeros(6), np.zeros(6)
    history, margin = [], vf.copy()
    losses, best = [], 0
    for t in range(length):
        p = expit(f)
        g, h = y-p, np.maximum(p*(1.-p), 1.e-6)
        cols = rng.permutation(active)[:width]
        order = draw.permutation(len(y))
        rows = order[:size]
        if name == "context":
            tables, inc, part = context._step(grid, sizes, coords, cols, rows, order[size:2*size],
                                              g, h, "axis", trace)
            trace["tables"] += len(tables)
            stats += part
            f += inc
        else:
            if name in hinge.RECIPES or name in ("axis", "shrink"):
                table, ids = _lattice_step(grid, sizes, coords, cols, rows, g, h, f, y, name, counts, splits)
            else:
                fraction = rule.fraction if t % rule.period == 0 else 0.
                adapted = (align(grid, sizes, coords, cols, rows, g, h,
                                 settings("ladder")[spec.slot][1], "refine") if fraction else coords)
                table, ids, _ = trajectory._step(grid, sizes, adapted, f, y, g, h, cols, rows,
                                                all_rows, [seed, t, 165], spec, fraction)
            tables = (table,)
            f += table.values[ids]
        _record(history, tables, z, vf)
        losses.append(np.mean(np.logaddexp(0., vf)-target*vf))
        if losses[-1] < losses[best]:
            best = t
        if t-best >= 50:
            break
    curve = np.asarray(losses)
    n = int(path_weights([curve], len(target))[0][0])
    margin = _selected(history, margin, n)
    if not np.isfinite(margin).all() or np.mean(np.logaddexp(0., margin)-target*margin) != curve[n-1]:
        raise ArithmeticError("Validation margin did not reproduce its selected loss")
    if name == "context":
        trace.update(n=len(curve), splits=stats[1], evidence=stats[3], pairs=stats[4],
                     root=stats[5], root_pair=stats[6], continued=stats[7])
    elif name in hinge.RECIPES or name in ("route", "axis", "shrink"):
        trace = dict(n=len(curve), occupied=int(counts[0]), accepted=int(counts[1]), mass=counts[2],
                     gain=counts[3], saved=counts[4], bound=counts[5])
        if name in hinge.RECIPES:
            trace.update(pairs=int(splits[0]), moved=int(splits[1]), distance=int(splits[2]),
                         surplus=splits[3], cost=splits[4], roots=int(splits[5]), width=width)
    return curve, n, margin, trace


def _path(bank, valid, spec, position, name):
    seed = bank.seed + position
    curve, n, margin, inner = _inner(bank.inner, *valid, seed, bank.length, spec, name)
    args = bank.full, bank.y, seed, n
    if name == "smooth":
        fit, stats, full, tables = start._train(*args, spec, name)
        inner.update(full=full, tables=tables)
        return Path(curve, n, margin, fit, stats, 0), inner
    if name in ("slot2", "slot5"):
        fit, stats, mapped = trajectory.train(*args, spec)
        return Path(curve, n, margin, fit, stats, mapped), None
    if name == "context":
        fit, stats, full = context._train(*args, "axis")
        mapped = full["mapped"]
    elif name in hinge.RECIPES:
        fit, stats, mapped, full = hinge._train(*args, name)
    else:
        fit, stats, mapped, full = refit._train(*args, spec, "axis" if name == "route" else name)
    return Path(curve, n, margin, fit, stats, mapped), dict(inner=inner, full=full)


def build_paths(bank, specs, components=("route", "hinge")):
    """Return shared paths and named unprojected pieces with selected raw validation scores."""
    names = dict.fromkeys((*components, "axis"))
    if any(k not in hinge.RECIPES and k not in ("axis", "route", "shrink") for k in names):
        raise ValueError("Unknown path component")
    if len(specs) != 6 or any(s.slot != i or s.bins != bank.bins for i, s in enumerate(specs)):
        raise ValueError("Expected the six ordered recipes on the common grid")
    valid = bank.y[bank.tr], _encode(bank.x[bank.va], bank.inner[1]), bank.y[bank.va]
    paths = [None]*6
    for i in (2, 5):
        paths[i], _ = _path(bank, valid, specs[i], i, "slot"+str(i))
    paths[0], context_trace = _path(bank, valid, specs[0], 0, "context")
    paths[4], start_trace = _path(bank, valid, specs[4], 4, "smooth")
    pieces = {}
    for name in names:
        i = 3 if name in ("axis", "shrink") else 1
        pieces[name] = _path(bank, valid, specs[i], i, name)
    return paths, context_trace, start_trace, pieces
