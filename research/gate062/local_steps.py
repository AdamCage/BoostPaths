"""Evaluate alternate prefixes on the *same* Gate states, including unseen rows."""

import numpy as np
from prefix import SELECTED, _loss, grow, njit, prepare, shuffle, step, stream

ARMS = ("gate", "early", "fb", "rand", "prev")


@njit(cache=True)
def replay(xt, sizes, gaps, y, draws, init, rng, schedule, ts):
    """Replay the entire path for energy accounting. Store only sampled states."""
    z = np.full(len(y), init)
    old = _loss(z, y)
    rounds, depth = draws.shape[:2]
    attempts = np.zeros(depth, np.int32)
    trace = np.zeros((depth, 5))
    cols = np.full((rounds, depth), -1, np.int32)
    cuts = np.zeros((rounds, depth))
    nr = len(ts)
    table = np.zeros((nr, 5, 1 << depth))
    rms = np.zeros((rounds, 5))
    diag = np.zeros((nr, 5, 5))
    tpos = 0
    for t in range(rounds):
        g, h, ids, reached, gate, early = grow(
            xt,
            sizes,
            gaps,
            draws[t],
            z,
            y,
            rng,
            False,
            trace,
            attempts,
            cols[t],
            cuts[t],
        )
        chosen = (gate, early, reached, min(reached, schedule[t]), max(0, gate - 1))
        sampled = tpos < nr and ts[tpos] == t
        next_z = z
        next_old = old
        for a in range(5):
            d = chosen[a]
            trial, loss, w, r, _eta, b = step(g, h, ids, d, z, y, old, -1.0)
            rms[t, a] = r
            if a == 0:
                next_z = trial
                next_old = loss
            if sampled:
                end = 1 << d
                counts = np.zeros(end, np.int32)
                for k in ids:
                    counts[k % end] += 1
                diag[tpos, a, 0] = d
                diag[tpos, a, 1] = np.count_nonzero(counts)
                diag[tpos, a, 2] = counts[counts > 0].min()
                diag[tpos, a, 3] = np.sum(counts**2) / len(y)
                diag[tpos, a, 4] = b
                for k in range(1 << depth):
                    table[tpos, a, k] = w[k % end]
        if sampled:
            tpos += 1
        z = next_z
        old = next_old
    return cols[ts], cuts[ts], table, rms, diag, z


@njit(cache=True)
def evaluate(test, p, cols, cuts, table, rms, ts, before):
    """For each rival store Gate minus rival after matching one or all RMS lengths."""
    n = len(p)
    out = np.zeros((len(ts), 5, 4))
    energy = np.sqrt(np.sum(rms**2, axis=0))
    scale = np.ones(5)
    for a in range(5):
        if energy[a] > 0:
            scale[a] = energy.min() / energy[a]
    for j in range(len(ts)):
        t = ts[j]
        for i in range(n):
            key = 0
            for d in range(cols.shape[1]):
                if cols[j, d] >= 0 and test[i, cols[j, d]] > cuts[j, d]:
                    key += 1 << d
            z = before[j, i]
            base = np.log1p(np.exp(z))
            gate = table[j, 0, key]
            for a in range(5):
                v = table[j, a, key]
                out[j, a, 0] += np.log1p(np.exp(z + v)) - base - p[i] * v
                out[j, a, 1] += v * (p[i] - 0.5)
                out[j, a, 2] += (
                    np.log1p(np.exp(z + v * scale[a])) - base - p[i] * v * scale[a]
                )
                if a and rms[t, 0] > 0.0 and rms[t, a] > 0.0:
                    target = min(rms[t, 0], rms[t, a])
                    u = gate * (target / rms[t, 0])
                    w = v * (target / rms[t, a])
                    out[j, a, 3] += (
                        np.log1p(np.exp(z + u))
                        - np.log1p(np.exp(z + w))
                        - p[i] * (u - w)
                    )
    return out / n


def inspect_steps(x, y, test, p, est, common):
    prep = prepare(x)
    rows = []
    seed = common["seed"] + 24576
    for m, path in enumerate(est.paths_):
        draws, rng = stream(prep, SELECTED, 512, seed, m)
        schedule = shuffle((path.splits >= 0).sum(axis=1), seed, m)
        ts = np.arange(0, 512, 16) + np.random.default_rng([seed, 62032, m]).integers(
            16, size=32
        )
        cols, cuts, table, rms, diag, z = replay(
            *prep, y, draws, path.init, rng, schedule, ts
        )
        np.testing.assert_allclose(rms[:, 0], path.stats[:, 0], rtol=0.0, atol=2.0e-15)
        np.testing.assert_allclose(
            z, path.margins(x, [512])[:, 0], rtol=0.0, atol=1.0e-13
        )
        before = np.full((len(ts), len(test)), path.init)
        before[ts > 0] = path.margins(test, ts[ts > 0]).T
        values = evaluate(test, p, cols, cuts, table, rms, ts, before)
        for j, t in enumerate(ts):
            row = dict(**common, path=m, tree=t + 1)
            for k, tag in enumerate(ARMS):
                d, occupied, smallest, size, halves = diag[j, k]
                use = cols[j, : int(d)]
                change, signal, scaled, matched = values[j, k]
                row.update(
                    {
                        tag + "_depth": int(d),
                        tag + "_pair": int(0 in use and 1 in use),
                        tag + "_leaves": int(occupied),
                        tag + "_small": int(smallest),
                        tag + "_size": size,
                        tag + "_halved": int(halves),
                        tag + "_rms": rms[t, k],
                        tag + "_risk": change,
                        tag + "_signal": signal,
                        tag + "_energy": scaled,
                    }
                )
                if k:
                    row[tag + "_match"] = matched
            rows.append(row)
    return rows
