"""Study 062. Direct prefix choice with the exact proposal stream of 061."""

import numpy as np

from boostpaths.maxbias_kernel import blend, njit, split
from boostpaths.search import SearchBoost
from boostpaths.symmetric import (
    SELECTED,
    Path,
    Profile,
    choose_profile,
    prepare,
    proposals,
)
from boostpaths.symmetric_kernel import _loss

MODES = ("gate", "early", "fb", "rand")


@njit(cache=True)
def grow(xt, sizes, gaps, draws, z, y, rng, early, trace, attempts, cols, cuts):
    """Populate the reachable structure. In Early mode actually stop searching."""
    g, h = np.empty(len(y)), np.empty(len(y))
    for i in range(len(y)):
        p = 1.0 / (1.0 + np.exp(-z[i]))
        g[i] = p - y[i]
        h[i] = p * (1.0 - p)
    ids = np.zeros(len(y), np.int32)
    reached, gate, first = 0, 0, 0
    if np.count_nonzero(sizes):
        for d in range(len(draws)):
            attempts[d] = draws.shape[1]
            col, cut, alpha = split(
                xt, sizes, gaps, draws[d], g, ids, 1 << d, 1, 8, rng, 0.0, trace[d]
            )
            if col < 0:
                break
            if alpha == 0.0 and early:
                # The just-scored bit in ids is removed by masking at prediction.
                break
            cols[d], cuts[d] = col, cut
            reached = d + 1
            if alpha > 0.0:
                gate = d + 1
                if first == d:
                    first = d + 1
    return g, h, ids, reached, gate, first


@njit(cache=True)
def step(g, h, ids, depth, z, y, old, target):
    width = 1 << depth
    retained = ids & np.int32(width - 1)
    w = blend(retained, g, h, width, np.zeros(width), 1.0)
    delta = w[retained]
    rms = np.sqrt(np.mean(delta**2))
    eta = 0.04
    if target >= 0.0:
        eta = target / rms if rms > 1.0e-15 else 0.0
    for b in range(41):
        trial = z + eta * delta
        loss = _loss(trial, y)
        if np.isfinite(loss) and loss <= old + 1.0e-14:
            return trial, loss, eta * w, eta * rms, eta, b
        eta *= 0.5
    raise ValueError("Descent check failed")


@njit(cache=True)
def train(xt, sizes, gaps, y, draws, init, mode, rng, schedule, targets, exit_early):
    rounds, depth = draws.shape[:2]
    cols = np.full((rounds, depth), -1, np.int32)
    cuts = np.zeros((rounds, depth))
    values = np.zeros((rounds, 1 << depth))
    stats = np.zeros((rounds, 5))
    attempts = np.zeros((rounds, depth), np.int32)
    trace = np.zeros((rounds, depth, 5))
    z = np.full(len(y), init)
    old = _loss(z, y)
    for t in range(rounds):
        g, h, ids, reached, gate, first = grow(
            xt,
            sizes,
            gaps,
            draws[t],
            z,
            y,
            rng,
            mode == 1 and exit_early,
            trace[t],
            attempts[t],
            cols[t],
            cuts[t],
        )
        chosen = (gate, first, reached, min(reached, schedule[t]))[mode]
        z, old, w, rms, eta, b = step(g, h, ids, chosen, z, y, old, targets[t])
        cols[t, chosen:] = -1
        cuts[t, chosen:] = 0.0
        values[t, : len(w)] = w
        stats[t, 0], stats[t, 1], stats[t, 2], stats[t, 3], stats[t, 4] = (
            rms,
            eta,
            old,
            b,
            len(w),
        )
    return cols, cuts, values, stats, attempts, trace


def stream(prep, p, rounds, seed, m):
    draws = proposals(
        prep, Profile(p.depth, 16, 1.0, rounds), seed if m == 0 else [seed, 48307, m]
    )
    return np.ascontiguousarray(draws[:, :, : p.trials]), np.random.default_rng(
        [seed, 61201, m]
    )


def shuffle(depths, seed, m):
    rng = np.random.default_rng([seed, 62031, m])
    out = depths.astype(np.int64)
    for i in range(0, len(out), 16):
        rng.shuffle(out[i : i + 16])
    return out


class PrefixBoost(SearchBoost):
    """Research estimator. A trace includes scores of rejected levels, a path does not."""

    def __init__(
        self,
        *,
        mode="gate",
        fixed3=False,
        rounds=512,
        seed=0,
        calibrate=True,
        targets=None,
        exit_early=True,
    ):
        super().__init__(
            policy="profile", center=True, rounds=rounds, seed=seed, calibrate=calibrate
        )
        self.mode, self.fixed3 = mode, fixed3
        self.targets, self.exit_early = targets, exit_early

    def _run(self, x, y, seed):
        p = choose_profile(x, SELECTED, not self.fixed3)
        prep = prepare(x)
        init = float(np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5)))
        paths, attempts, traces = [], [], []
        for m in range(3):
            draws, rng = stream(prep, p, self.rounds, seed, m)
            schedule = np.zeros(self.rounds, np.int64)
            if self.mode == "rand":
                ref = train(
                    *prep, y, draws, init, 0, rng, schedule, self._targets, False
                )
                schedule = shuffle(np.count_nonzero(ref[0] >= 0, axis=1), seed, m)
            result = train(
                *prep,
                y,
                draws,
                init,
                MODES.index(self.mode),
                rng,
                schedule,
                self._targets,
                self.exit_early,
            )
            paths.append(Path(init, x.shape[1], *result[:4]))
            attempts.append(result[4])
            traces.append(result[5])
        self.trace_ = np.stack(traces)
        return paths, np.stack(attempts)

    def fit(self, x, y, *, folds=None):
        if self.mode not in MODES or not isinstance(self.fixed3, bool):
            raise ValueError("Invalid prefix specification")
        self._targets = np.full(self.rounds, -1.0)
        if self.targets is not None:
            v = np.ascontiguousarray(self.targets, dtype=float)
            if v.shape != (self.rounds,) or not np.isfinite(v).all() or (v < 0.0).any():
                raise ValueError("Invalid RMS schedule")
            self._targets = v
        super().fit(x, y, folds=folds)
        if self.fixed3:
            self.depth_ = 3
        if self.fallback_:
            self.attempts_ = np.zeros((3, self.rounds, self.depth_), np.int32)
            self.trace_ = np.zeros((*self.attempts_.shape, 5))
        return self
