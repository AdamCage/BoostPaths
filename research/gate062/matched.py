"""062 sensitivity study. Two fits linked only inside their own training split."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from prefix import SELECTED, Path, _loss, grow, njit, prepare, step, stream
from simulation import ENDPOINTS, HERE, KEYS, dataset, design, save

from boostpaths.direction import calibration_params
from boostpaths.symmetric import _margin


@njit(cache=True)
def candidate(xt, sizes, gaps, draw, z, y, rng, cols, cuts, mode, wanted):
    attempts = np.zeros(3, np.int32)
    trace = np.zeros((3, 5))
    g, h, ids, reach, last, stop = grow(
        xt, sizes, gaps, draw, z, y, rng, False, trace, attempts, cols, cuts
    )
    d = (last, stop, min(reach, wanted))[mode]
    cols[d:] = -1
    cuts[d:] = 0.0
    return g, h, ids, d


@njit(cache=True)
def coupled(xt, sizes, gaps, y, draws, init, rng):
    """Match both live paths at their smaller natural RMS, including zero."""
    cols = np.full((2, 512, 3), -1, np.int32)
    cuts = np.zeros((2, 512, 3))
    values = np.zeros((2, 512, 8))
    rms = np.zeros((2, 512))
    za, zb = np.full(len(y), init), np.full(len(y), init)
    la, lb = _loss(za, y), _loss(zb, y)
    halvings = 0
    for t in range(512):
        ga, ha, ia, da = candidate(
            xt, sizes, gaps, draws[t], za, y, rng, cols[0, t], cuts[0, t], 0, 0
        )
        gb, hb, ib, db = candidate(
            xt, sizes, gaps, draws[t], zb, y, rng, cols[1, t], cuts[1, t], 1, 0
        )
        r = min(
            step(ga, ha, ia, da, za, y, la, -1.0)[3],
            step(gb, hb, ib, db, zb, y, lb, -1.0)[3],
        )
        if r <= 1.0e-15:
            r = 0.0
        for _b in range(41):
            a = step(ga, ha, ia, da, za, y, la, r)
            c = step(gb, hb, ib, db, zb, y, lb, r)
            if a[5] == c[5] == 0:
                break
            r *= 0.5
        assert a[5] == c[5] == 0
        halvings += _b
        za, la = a[0], a[1]
        zb, lb = c[0], c[1]
        values[0, t, : 1 << da] = a[2]
        values[1, t, : 1 << db] = c[2]
        rms[0, t] = a[3]
        rms[1, t] = c[3]
    return cols, cuts, values, rms, halvings, 0


@njit(cache=True)
def block(xt, sizes, gaps, y, draws, z, rng, rand, wanted, target):
    """Return a tentative 16-tree block without mutating its input logits."""
    cols = np.full((16, 3), -1, np.int32)
    cuts = np.zeros((16, 3))
    values = np.zeros((16, 8))
    rms = np.zeros(16)
    depths = np.zeros(16, np.int64)
    loss = _loss(z, y)
    ok = True
    for i in range(16):
        g, h, ids, d = candidate(
            xt,
            sizes,
            gaps,
            draws[i],
            z,
            y,
            rng,
            cols[i],
            cuts[i],
            2 if rand else 0,
            wanted[i],
        )
        if rand and d != wanted[i]:
            ok = False
        depths[i] = d
        r = target if d else 0.0
        z, loss, w, rms[i], _, b = step(g, h, ids, d, z, y, loss, r)
        values[i, : len(w)] = w
        if b > 0 or (r > 0.0 and rms[i] == 0.0):
            ok = False
    return ok, z, cols, cuts, values, rms, depths


@njit(cache=True)
def aligned(xt, sizes, gaps, y, draws, init, rng, targets, perms):
    cols = np.full((2, 512, 3), -1, np.int32)
    cuts = np.zeros((2, 512, 3))
    values = np.zeros((2, 512, 8))
    rms = np.zeros((2, 512))
    za, zb = np.full(len(y), init), np.full(len(y), init)
    halvings, skips = 0, 0
    for j in range(32):
        t = j * 16
        window = draws[t : t + 16]
        wanted = np.zeros(16, np.int64)
        target = targets[t]
        for _b in range(41):
            a = block(xt, sizes, gaps, y, window, za, rng, False, wanted, target)
            active = np.where(a[6] > 0)[0]
            # Restriction of a uniform permutation is uniform on the active positions.
            order = perms[j]
            wanted.fill(0)
            wanted[active] = a[6][order[a[6][order] > 0]]
            c = block(xt, sizes, gaps, y, window, zb, rng, True, wanted, target)
            if a[0] and c[0]:
                break
            target *= 0.5
        halvings += _b
        if not (a[0] and c[0]):
            skips += 1
            continue
        za, zb = a[1], c[1]
        for k, r in enumerate((a, c)):
            cols[k, t : t + 16] = r[2]
            cuts[k, t : t + 16] = r[3]
            values[k, t : t + 16] = r[4]
            rms[k, t : t + 16] = r[5]
    return cols, cuts, values, rms, halvings, skips


def pair(x, y, test, seed, tag, targets):
    paths = [[], []]
    prep = prepare(x)
    init = float(np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5)))
    audit = np.zeros(7)
    for m in range(3):
        draws, rng = stream(prep, SELECTED, 512, seed, m)
        args = (*prep, y, draws, init, rng)
        if tag == "early":
            result = coupled(*args)
        else:
            shuf = np.random.default_rng([seed, 62031, m])
            perms = np.stack([shuf.permutation(16) for _ in range(32)])
            result = aligned(*args, targets, perms)
        cols, cuts, values, rms, halves, skips = result
        depths = (cols >= 0).sum(axis=2)
        if tag == "rand":
            hist = np.sort(depths.reshape(2, 32, 16), axis=2)
            assert np.array_equal(hist[0], hist[1])
            assert np.array_equal(depths[0] == 0, depths[1] == 0)
        delta = np.abs(rms[0] - rms[1]).max()
        assert delta < 1.0e-14
        audit[0] = max(audit[0], delta)
        audit[1:] += np.array(
            [
                np.sum(rms[0] ** 2),
                np.sum(rms[0] == 0),
                halves,
                skips,
                np.sum(depths[0] != depths[1]),
                np.sum(rms[0] > 0),
            ]
        )
        for k in range(2):
            paths[k].append(
                Path(init, x.shape[1], cols[k], cuts[k], values[k], np.zeros((512, 5)))
            )
    return np.stack([_margin(p, test) for p in paths]), audit


def one(args):
    i, h, t, targets = args
    x, y, test, p, seed, _, folds = dataset(KEYS["main"], i, h, t)
    rows = []

    def risk(v):
        return np.mean(np.logaddexp(0.0, v) - p * v)

    for tag in ("early", "rand"):
        oof = np.full((2, len(y)), np.nan)
        audits = []
        for k, (a, v) in enumerate(folds):
            oof[:, v], audit = pair(x[a], y[a], x[v], seed + 8192 * k, tag, targets)
            audits.append(audit)
        z, audit = pair(x, y, test, seed + 24576, tag, targets)
        audits = np.stack([*audits, audit])
        row = {
            "rep": i,
            "shape": h,
            "theta": t,
            "rival": tag,
            "max_error": audits[:, 0].max(),
            "energy": audit[1] / 3,
            "zeros": audits[:, 2].sum(),
            "halvings": audits[:, 3].sum(),
            "skipped": audits[:, 4].sum(),
            "different": audits[:, 5].sum(),
            "positive": audits[:, 6].sum(),
        }
        for j, key in enumerate(("gate", "other")):
            a, b = calibration_params(oof[j], y)
            row[key + "_slope"] = a
            row[key + "_cal"] = risk(a * z[j] + b)
            row[key + "_raw"] = risk(z[j])
        rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    n, _, schedules = design(
        pd.read_csv(HERE / "pilot.csv"), pd.read_csv(HERE / "pilot_grid.csv")
    )
    jobs = [(i, h, t, schedules[h, t]) for i in range(n) for h, t in ENDPOINTS]
    rows = one(jobs[0])
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for batch in pool.map(one, jobs[1:]):
            rows.extend(batch)
    save(pd.DataFrame(rows), HERE / "matched.csv", args.check)
