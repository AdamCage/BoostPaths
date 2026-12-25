"""Fixed-grid, binary Newton stumps for interventions in 055.

No native engine, bin fitting or evaluation labels. All sums use float64. This
models the split cost in 051, with exact row counts instead of LightGBM's
Hessian-based count approximation. Ties use lower feature, then higher cut.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.special import expit, logit


MODES = ("standard", "history", "zero", "shuffle")


def _integer(value, low, high=None):
    return (isinstance(value, Integral) and not isinstance(value, (bool, np.bool_))
            and value >= low and (high is None or value <= high))


def _argmax(scores, valid):
    if not len(scores):
        return -1
    i = int(np.argmax(np.where(valid, scores, -np.inf)))
    return i if valid[i] and scores[i] > 0 else -1


@dataclass(frozen=True)
class State:
    """One pre-decision state, including ineligible scores for auditing.

    valid checks counts and Hessians only. A winner also needs positive score.
    left/right are actual shrunken logit updates. The three adjusted scores
    equal gain on the first two trees, even if the raw deltas differ.
    """
    t: int
    valid: np.ndarray
    gain: np.ndarray
    history: np.ndarray
    zero: np.ndarray
    shuffle: np.ndarray
    left: np.ndarray
    right: np.ndarray
    parent: float
    delta_history: np.ndarray
    delta_zero: np.ndarray
    delta_shuffle: np.ndarray
    hessian_left: np.ndarray
    hessian_right: np.ndarray

    def winner(self, mode="standard"):
        if mode not in MODES:
            raise ValueError(f"Unknown rule {mode}")
        return _argmax(self.gain if mode == "standard" else getattr(self, mode), self.valid)


@dataclass(frozen=True)
class Run:
    """Column t is the logit after t trees. Decision arrays use index t-1.

    A stopped run pads logits by their last value and choices with -1. If
    trace=True, steps contains attempted decisions including an endogenous
    stop, but no attempts beyond a requested stop. Otherwise steps is empty.
    """
    train: np.ndarray
    test: np.ndarray
    choice: np.ndarray
    repeats: np.ndarray
    fallback: np.ndarray
    n_trees: int
    reason: str
    steps: tuple[State, ...]


class StumpControl:
    """Cache one training design and fixed per-feature thresholds across arms.

    Each candidate ID indexes feature, threshold and n_left. Exact duplicate
    thresholds on one feature collapse. Different cut values that happen to
    induce the same training partition are still distinct decisions.
    """

    def __init__(self, X, y, Xtest, thresholds, *, eta=.07, l2=3., min_data_in_leaf=10,
                 min_hessian=1., lam=.5):
        self.X, self.Xtest = (np.array(x, dtype=np.float64, copy=True) for x in (X, Xtest))
        self.y = np.array(y, dtype=np.float64, copy=True)
        if (self.X.ndim != 2 or not self.X.size or self.Xtest.ndim != 2
                or self.Xtest.shape[1] != self.X.shape[1]
                or not np.isfinite(self.X).all() or not np.isfinite(self.Xtest).all()
                or self.y.shape != (len(self.X),) or not np.array_equal(np.unique(self.y), [0, 1])):
            raise ValueError("Expected finite aligned matrices and both binary classes in y")
        if (not _integer(min_data_in_leaf, 1) or not np.isfinite([eta, l2, min_hessian, lam]).all()
                or not 0 < eta <= 1 or l2 <= 0 or min_hessian < 0 or lam < 0):
            raise ValueError("Invalid stump parameters (positive eta and L2 required)")
        self.eta, self.l2, self.lam = float(eta), float(l2), float(lam)
        self.min_data_in_leaf, self.min_hessian = int(min_data_in_leaf), float(min_hessian)
        self.base = float(logit(self.y.mean()))
        if len(thresholds) != self.X.shape[1]:
            raise ValueError("Provide one threshold sequence per column")
        self._order = np.argsort(self.X, axis=0, kind="stable")
        cuts, counts = [], []
        for j, values in enumerate(thresholds):
            a = np.asarray(values, dtype=np.float64)
            if a.ndim != 1 or not np.isfinite(a).all():
                raise ValueError("Thresholds must be finite one-dimensional sequences")
            cuts.append(np.unique(a)[::-1])
            counts.append(np.searchsorted(self.X[self._order[:, j], j], cuts[-1], side="right"))
        self.feature = np.repeat(np.arange(len(cuts)), [len(a) for a in cuts])
        self.threshold = np.concatenate(cuts)
        self.n_left = np.concatenate(counts)
        self._sizes_ok = ((self.n_left >= self.min_data_in_leaf)
                          & (len(self.y)-self.n_left >= self.min_data_in_leaf))

    def _sums(self, values):
        # Cumulative exact-row sums in feature order. A zero prefix handles
        # extreme cuts even when no training row goes to the left child.
        prefix = np.empty((len(values)+1, self.X.shape[1]), dtype=np.float64)
        prefix[0] = 0.
        np.cumsum(values[self._order], axis=0, out=prefix[1:])
        return prefix[self.n_left, self.feature]

    def _state(self, z, previous, shuffled, t):
        p = expit(z)
        g, h = p-self.y, p*(1.-p)
        gp, hp = g.sum(), h.sum()
        gl, hl = self._sums(g), self._sums(h)
        gr, hr = gp-gl, hp-hl
        valid = self._sizes_ok & (hl >= self.min_hessian) & (hr >= self.min_hessian)
        vl, vr = -self.eta*gl/(hl+self.l2), -self.eta*gr/(hr+self.l2)
        vp = -self.eta*gp/(hp+self.l2)
        gain = gl*gl/(hl+self.l2) + gr*gr/(hr+self.l2) - gp*gp/(hp+self.l2)
        n = len(g)
        zero = self.n_left*vl**2 + (n-self.n_left)*vr**2 - n*vp**2

        def delta(d):
            # Sum of d_i^2 cancels between children and parent.
            return zero - 2*((vl-vr)*self._sums(d) + (vr-vp)*d.sum())

        hist, perm = delta(previous), delta(shuffled)
        coefficient = self.lam/self.eta if t >= 3 else 0.

        def adjust(change):
            return gain - coefficient*np.maximum(change, 0.)

        return State(t, valid, gain, adjust(hist), adjust(zero), adjust(perm), vl, vr,
                     float(vp), hist, zero, perm, hl, hr)

    @staticmethod
    def _choose(state, rule, last):
        if rule in MODES:
            return state.winner(rule), False
        # Interventions use plain gain. Recompute both leaf values on today's
        # derivatives, even when imposing yesterday's feature and threshold.
        if rule == "switch" and last >= 0:
            ok = state.valid.copy()
            ok[last] = False
            other = _argmax(state.gain, ok)
            if other >= 0:
                return other, False
        elif rule != "switch":
            i = last if rule == "repeat" else int(rule)
            if i >= 0 and state.valid[i] and state.gain[i] > 0:
                return i, False
        return state.winner(), True

    def fit(self, mode="standard", *, rounds=80, seed=0, repeat_mask=None, stop_after=None,
            overrides=None, trace=False):
        """Train one trajectory. Tree numbers start at 1, candidate IDs at 0.

        mode: standard/history/zero/shuffle. A single uniform permutation over
        training rows is shared by all cuts per t >= 3 in every arm.
        repeat_mask: bool[rounds], entry 0 ignored. From t=2 force the prior
        ID if True or the best other ID if False. Missing interventions fall
        back to plain gain and set fallback[t-1].
        overrides: {t: rule or candidate ID}, taking priority over the mask.
        Rules include all modes, 'repeat', 'switch' and 'stop'. For a single
        deviation on tree 3 use fit(overrides={3: 'history'}). Subsequent
        ordinary steps are refitted on the resulting state.
        stop_after: nonnegative cap on completed trees, including zero.
        """
        if mode not in MODES or not _integer(rounds, 1) or not _integer(seed, 0):
            raise ValueError("Invalid mode, rounds or seed")
        if stop_after is not None and not _integer(stop_after, 0, rounds):
            raise ValueError("stop_after must be in [0, rounds]")
        if repeat_mask is not None:
            repeat_mask = np.asarray(repeat_mask)
            if repeat_mask.shape != (rounds,) or repeat_mask.dtype.kind != "b":
                raise ValueError("Expected a boolean repeat mask of length rounds")
        if overrides is None:
            overrides = {}
        if not isinstance(overrides, Mapping):
            raise ValueError("overrides must map one-based tree numbers to interventions")
        for t, rule in overrides.items():
            named = isinstance(rule, str) and rule in (*MODES, "repeat", "switch", "stop")
            if (not _integer(t, 1, rounds)
                    or not (named or _integer(rule, 0, len(self.threshold)-1))):
                raise ValueError("Invalid override step, rule or threshold ID")

        rng = np.random.default_rng(seed)
        train = np.empty((len(self.y), rounds+1))
        test = np.empty((len(self.Xtest), rounds+1))
        train[:, 0] = test[:, 0] = self.base
        prev = np.zeros_like(self.y)
        choice = np.full(rounds, -1, dtype=int)
        repeats, fallback = np.zeros((2, rounds), dtype=bool)
        steps = []
        completed, last, reason = 0, -1, "budget"
        for k in range(rounds):
            t = k+1
            if stop_after == k:
                reason = "stop_after"
                break
            rule = mode
            if repeat_mask is not None and k:
                rule = "repeat" if repeat_mask[k] else "switch"
            rule = overrides.get(t, rule)
            if rule == "stop":
                reason = "override_stop"
                break
            shuffled = rng.permutation(prev) if t >= 3 else prev
            state = self._state(train[:, k], prev, shuffled, t)
            if trace:
                steps.append(state)
            i, fallback[k] = self._choose(state, rule, last)
            if i < 0:
                reason = "no_positive_split"
                break
            j, cut = self.feature[i], self.threshold[i]
            vl, vr = state.left[i], state.right[i]
            prev = np.where(self.X[:, j] <= cut, vl, vr)
            train[:, t] = train[:, k]+prev
            test[:, t] = test[:, k]+np.where(self.Xtest[:, j] <= cut, vl, vr)
            choice[k], repeats[k] = i, i == last
            completed, last = t, i
        for z in (train, test):
            z[:, completed+1:] = z[:, completed:completed+1]
        return Run(train, test, choice, repeats, fallback, completed, reason, tuple(steps))
