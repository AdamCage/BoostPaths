"""Exhaustive row-based audit of dense CPU threshold searches in the 055 trace.

The native bin edges and the C++ permutation are exogenous inputs. All partitions,
screening rules, scores and leaf priorities are recomputed from original rows.
Tree IDs start at 1. State, feature, bin and LightGBM leaf slots start at 0.
"""
import csv
import io
from dataclasses import dataclass
from math import isclose, log

import numpy as np

from .trace_capture import Config, HISTORY, Observation, capture, has_trace, inputs

EPS = float(np.float32(1e-15))
SCORED = ("raw_gain", "penalty", "pass")


@dataclass(frozen=True, slots=True)
class Candidate:
    tree: int
    state: int           # birth state of this node, even when reused by a later queue
    leaf: int            # slot can be reused by its left child
    node: str            # immutable branch path, e.g. rootLR
    feature: int
    bin_id: int
    threshold: float
    n_left: int
    n_right: int
    estimated_right: int
    h_left: float
    h_right: float
    status: str
    raw: float | None    # after min_gain, before trajectory cost
    cost: float | None
    net: float | None
    delta: tuple[float, ...]  # unclipped, order HISTORY, zero before tree 3
    error: float | None  # max abs discrepancy vs native raw, cost, net

    def score(self, config: Config):
        """Counterfactual only at this exact state, with the original base profile."""
        if self.raw is None:
            return None
        return self.raw - config.penalty / config.eta * max(0., self.delta[HISTORY.index(config.history)])


@dataclass(frozen=True)
class State:
    tree: int
    index: int
    nodes: tuple[str, ...]  # in leaf slot order
    queue: tuple[Candidate | None, ...]
    winner: Candidate | None


@dataclass
class Audit:
    candidates: dict[tuple[int, str], list[Candidate]]
    states: list[State]
    attempted_leaves: list[int]  # includes the terminating attempt, if any

    def pool(self, state: State):
        """Every bin edge for every open leaf, including masked and skipped edges."""
        return (c for node in state.nodes for c in self.candidates[state.tree, node])


def choose(candidates, config: Config):
    """Best positive score, breaking ties by feature, leaf slot, descending bin."""
    ranked = ((c.score(config), c) for c in candidates if c.raw is not None and c.raw > 0)
    return max(((value, -c.feature, -c.leaf, c.bin_id, c) for value, c in ranked if value > 0),
               default=(None,))[-1]


def _require(ok, *info):
    if not ok:
        raise AssertionError(info)


def _near(a, b, where, tol=1e-10):
    _require(isclose(a, b, abs_tol=tol, rel_tol=tol), where, a, b)


class _Events:
    def __init__(self, data):
        self.rows = csv.reader(io.StringIO(data.decode("ascii")))
        self.row = next(self.rows, None)

    @property
    def tag(self):
        return self.row[0] if self.row else None

    def take(self, tag):
        _require(self.tag == tag, "event", tag, self.row)
        row = self.row
        self.row = next(self.rows, None)
        return row[1:]

    def edges(self, X, config):
        cuts = {}
        while self.tag == "I":
            f = int(self.row[1])
            _require(0 <= f < X.shape[1] and f not in cuts, "feature", f)
            ids = []
            for i in range(len(X)):
                a, b, k = map(int, self.take("I"))
                _require((a, b) == (f, i), "bin membership", a, b)
                ids.append(k)
            thresholds = []
            while self.tag == "B":
                a, b, value = self.take("B")
                _require((int(a), int(b)) == (f, len(thresholds)), "bin order", a, b)
                thresholds.append(float(value))
            _require(0 < len(thresholds) < config.bins and np.all(np.diff(thresholds) > 0),
                     "invalid boundaries", f, thresholds)
            bins = np.searchsorted(thresholds, X[:, f], side="left")
            np.testing.assert_array_equal(bins, ids)
            cuts[f] = (thresholds, bins)
        _require(bool(cuts), "No nontrivial binned columns")
        return cuts

    def derivatives(self, y, z, previous, t, cfg):
        # Match the float32 binary objective using the two signs explicitly.
        labels = 2 * y - 1
        r = -labels / (1. + np.exp(labels * z))
        g = np.float32(r).astype(float)
        h = np.float32(abs(r) * (1. - abs(r))).astype(float)
        native = np.asarray([self.take("R") for _ in y], dtype=float)
        np.testing.assert_array_equal(native[:, 0], np.arange(len(y)))
        np.testing.assert_array_equal(native[:, 1], g)
        np.testing.assert_array_equal(native[:, 2], h)
        perm = native[:, 4].astype(int)
        np.testing.assert_array_equal(native[:, 4], perm)
        np.testing.assert_array_equal(np.sort(perm) if t >= 3 else perm, np.arange(len(y)))
        zeros = np.zeros_like(z)
        d = previous if t >= 3 else zeros
        refs = np.stack((d, zeros, d[perm]), axis=1)
        expected = refs[:, HISTORY.index(cfg.history)] if cfg.penalty else zeros
        np.testing.assert_allclose(native[:, 3], expected, atol=1e-12, rtol=0.)
        return g, h, refs

    def scans(self):
        result = {}
        while self.tag == "F":
            key = tuple(map(int, self.take("F")))
            _require(key not in result, "duplicate scan", key)
            result[key] = []
            while self.tag == "C":
                result[key].append(self.take("C"))
        return result


@dataclass
class _Leaf:
    node: str
    rows: np.ndarray
    allowed: set[int]  # from raw gain of the parent, inherited before the penalty


def _filter(cfg, right, hr, left, hl):
    if right < cfg.min_data:
        return "right_count"
    if hr < cfg.min_hess:
        return "right_hess"
    if left < cfg.min_data:
        return "left_count"
    if hl < cfg.min_hess:
        return "left_hess"
    return None


def _enumerate(cfg, t, state, slot, leaf, cuts, scans, derivatives, mask):
    """One direct evaluation per edge. No histogram of gains or trajectory sums."""
    g, h, refs = derivatives
    rows = leaf.rows
    n = len(rows)
    total_h = float(h[rows].sum()) + 2 * EPS
    scale = n / total_h

    def terms(ids, H):
        G = float(g[ids].sum())
        v = -cfg.eta * G / (H + cfg.l2)
        return G * G / (H + cfg.l2), np.square(v - refs[ids]).sum(axis=0)

    parent_q, parent_dist = terms(rows, total_h)
    next_allowed = set()
    pool = []
    for f, (thresholds, bins) in cuts.items():
        skip = mask or ("parent" if f not in leaf.allowed else None)
        scan = scans.pop((slot, f), None)
        _require((scan is None) == bool(skip), "scan mask", t, state, slot, f, skip)
        # LightGBM rounds each bin's Hessian-equivalent count separately.
        nr_approx, visited = 0, 0
        local_bins = bins[rows]
        for k in reversed(range(len(thresholds))):
            ids = (local_bins == k + 1)
            nr_approx += int(float(h[rows[ids]].sum()) * scale + .5)
            left = rows[local_bins <= k]
            right = rows[local_bins > k]
            hr = float(h[right].sum()) + EPS
            hl = float(h[left].sum()) + EPS
            where = (t, state, slot, f, k)
            status = skip or _filter(cfg, nr_approx, hr, n - nr_approx, hl)
            raw = cost = net = error = None
            delta = ()
            if status is None:
                lq, ld = terms(left, hl)
                rq, rd = terms(right, hr)
                raw = lq + rq - (parent_q + cfg.min_gain)
                delta = tuple(map(float, ld + rd - parent_dist)) if t >= 3 else (0., 0., 0.)
                cost = cfg.penalty / cfg.eta * max(0., delta[HISTORY.index(cfg.history)])
                net = raw - cost
                status = "raw_gain" if raw <= 0 else "penalty" if net <= 0 else "pass"
                if raw > 0:
                    next_allowed.add(f)
            if not skip:
                _require(visited < len(scan), "missing edge", where)
                b, r, rh, flag, *scores = scan[visited]
                visited += 1
                _require((int(b), int(r), flag) == (k, nr_approx, status),
                         "screen", where, b, r, flag, nr_approx, status)
                _near(float(rh), hr, where)
                expected = (raw, cost, net) if raw is not None else ()
                _require(len(scores) == len(expected), "score count", where)
                for actual, value in zip(map(float, scores), expected, strict=True):
                    _near(actual, value, where)
                    error = max(error or 0., abs(actual - value))
                if status in ("left_count", "left_hess"):
                    skip = "after_break"
            pool.append(Candidate(t, state, slot, leaf.node, f, k, thresholds[k],
                                  len(left), len(right), nr_approx, hl, hr, status,
                                  raw, cost, net, delta, error))
        _require(visited == len(scan or []), "unexpected edge", t, state, slot, f)
    return pool, next_allowed


def _check_dump(tree, leaves, selected, X, derivatives, cfg, bias):
    """Check final partitions, split order, reported float32 gains and shrunk outputs."""
    g, h, _ = derivatives
    update = np.zeros(len(X))

    def visit(branch, node):
        if "split_feature" in branch:
            win = selected[branch["split_index"]]
            _require((node, branch["split_feature"], branch["threshold"]) ==
                     (win.node, win.feature, win.threshold), "dump split", node)
            _near(branch["split_gain"], win.net + cfg.min_gain, node, 1e-7)
            visit(branch["left_child"], node + "L")
            visit(branch["right_child"], node + "R")
        else:
            leaf = leaves[branch.get("leaf_index", 0)]
            _require(leaf.node == node, "dump leaf", node, leaf.node)
            ids = leaf.rows
            if selected:
                update[ids] = -cfg.eta * g[ids].sum() / (h[ids].sum() + cfg.l2)
            _near(branch["leaf_value"], update[ids[0]] + bias, node)

    _require(tree["num_leaves"] == len(leaves), "dump size")
    visit(tree["tree_structure"], "root")
    return update


def verify(X, y, observed: Observation):
    """Fail on any missing candidate, score mismatch, queue or stopping discrepancy."""
    X, y = inputs(X, y)
    cfg = observed.config
    cfg.params()  # validate the supported profile
    events = _Events(observed.events)
    result = Audit({}, [], [])
    bias = log(y.mean() / (1. - y.mean()))
    z = np.full(len(y), bias)
    prev = np.zeros(len(y))
    accepted = 0
    for t in range(1, cfg.rounds + 1):
        header = list(map(float, events.take("T")))
        _require(header == [t, len(X), cfg.eta, cfg.l2, cfg.min_data, cfg.min_hess, cfg.min_gain,
                            cfg.leaves, cfg.depth, cfg.penalty, HISTORY.index(cfg.history), cfg.seed],
                 "header", header)
        if t == 1:
            cuts = events.edges(X, cfg)
        deriv = events.derivatives(y, z, prev, t, cfg)
        leaves = [_Leaf("root", np.arange(len(y)), set(cuts))]
        children = (0,)
        selected = []
        for state in range(cfg.leaves - 1):
            index, left, right = map(int, events.take("S"))
            _require((index, left, right) == (state, children[0], children[-1] if state else -1),
                     "new leaves", t, state)
            scans = events.scans()
            mask = None
            if cfg.depth > 0 and len(leaves[left].node) - 4 >= cfg.depth:
                mask = "depth"
            elif all(len(leaves[j].rows) < 2 * cfg.min_data for j in children):
                mask = "size"
            for slot in children:
                leaf = leaves[slot]
                pool, allowed = _enumerate(cfg, t, state, slot, leaf, cuts, scans, deriv, mask)
                result.candidates[t, leaf.node] = pool
                leaf.allowed = allowed
            _require(not scans, "unexpected scans", t, state, list(scans))
            # Rebuild the full queue, including older leaves still competing.
            queue = []
            for slot, leaf in enumerate(leaves):
                top = choose(result.candidates[t, leaf.node], cfg)
                recorded, f, k, score = events.take("Q")
                pair = (-1, -1) if top is None else (top.feature, top.bin_id)
                _require((int(recorded), int(f), int(k)) == (slot, *pair),
                         "queue", t, state, slot, f, k, pair)
                _near(float(score), top.net if top else 0., (t, state, slot))
                queue.append(top)
            winner = choose((c for c in queue if c is not None), cfg)
            _require(events.take("W") == [str(winner.leaf if winner else -1)], "winner", t, state)
            result.states.append(State(t, state, tuple(x.node for x in leaves), tuple(queue), winner))
            if winner is None:
                break
            selected.append(winner)
            parent = leaves[winner.leaf]
            is_left = X[parent.rows, winner.feature] <= winner.threshold
            children = (winner.leaf, len(leaves))
            leaves[winner.leaf] = _Leaf(parent.node + "L", parent.rows[is_left], parent.allowed)
            leaves.append(_Leaf(parent.node + "R", parent.rows[~is_left], parent.allowed))
        _require(events.take("D") == [str(len(leaves))], "attempted leaves", t)
        result.attempted_leaves.append(len(leaves))
        if selected or t == 1:
            _require(accepted < len(observed.trees), "missing tree", t)
            prev = _check_dump(observed.trees[accepted], leaves, selected, X, deriv, cfg,
                               bias if t == 1 else 0.)
            z += prev
            accepted += 1
        if not selected:
            break
    _require(events.row is None and accepted == len(observed.trees), "incomplete replay", accepted)
    return result
