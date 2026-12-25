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
    error: float | None  # direct row sums vs native raw, cost, net
    direct_net: float | None
    recorded_net: float | None
    arithmetic_error: float | None  # reconstructed histogram vs native raw, cost, net
    children_gain: float | None
    shift: float | None

    def score(self, config: Config):
        """Counterfactual only at this exact state, with the original base profile."""
        if self.raw is None:
            return None
        cost = config.penalty / config.eta * max(0., self.delta[HISTORY.index(config.history)])
        if self.raw <= 0:
            return self.raw - cost  # diagnostic only, never eligible
        # Native C++ subtracts the cost before subtracting the common shift.
        return (self.children_gain - cost) - self.shift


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


def _check_order(pool, cfg):
    """Require the order from the recorded doubles, without consulting Q or W.

    Computing an ordinary row sum in another order can collapse two scores to
    equality. A disagreement with the direct order still requires the *original*
    double tolerance on both calculations. A wrong native ID always fails.
    """
    top = choose(pool, cfg)
    if top is None:
        _require(not any(c.status == "pass" for c in pool), "empty priority")
        return None
    eligible = [c for c in pool if c.status == "pass"]
    def priority(c, value):
        return value, -c.feature, -c.leaf, c.bin_id
    recorded = max(eligible, key=lambda c: priority(c, c.recorded_net))
    direct = max(eligible, key=lambda c: priority(c, c.direct_net))
    _require(recorded == top, "native double order", recorded, top)
    if direct != top:
        _near(direct.direct_net, top.direct_net, "row order")
        _near(direct.recorded_net, top.recorded_net, "recorded order")
    return top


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
            # BinMapper::FindBin in 4.7.0. All rows enter bin construction on
            # these small fixtures. A dense column often omits the empty zero bin.
            counts = np.bincount(bins, minlength=len(thresholds) + 1)
            omitted = int(counts.argmax()) if counts.max() / len(X) >= .7 else int(
                np.searchsorted(thresholds, 0., side="left"))
            cuts[f] = (thresholds, bins, omitted)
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
    G: float
    H: float
    hist: dict[int, np.ndarray]
    output: float = 0.


def _histograms(leaf, cuts, gh):
    """Reconstruct Dataset::FixHistogram in bin order, including empty bins."""
    for f, (thresholds, bins, omitted) in cuts.items():
        if f not in leaf.allowed:
            continue
        a = np.zeros((len(thresholds) + 1, 2))
        np.add.at(a, bins[leaf.rows], gh[leaf.rows])
        if omitted > 0:
            a[omitted] = leaf.G, leaf.H
            for b in range(len(a)):
                if b != omitted:
                    a[omitted] -= a[b]
        leaf.hist[f] = a


def _children(parent, winner, X, cuts, gh, cfg):
    """Reuse the larger child's histogram by subtraction as in the serial learner."""
    left = X[parent.rows, winner.feature] <= winner.threshold
    gr, hr = 0., EPS
    for g, h in parent.hist[winner.feature][winner.bin_id + 1:][::-1]:
        gr += float(g)
        hr += float(h)
    total_h = parent.H + 2 * EPS
    gl, hl = parent.G - gr, total_h - hr
    # The right child's sums and output are derived again from the stored left.
    gr, hr = parent.G - gl, total_h - hl
    a = _Leaf(parent.node + "L", parent.rows[left], parent.allowed,
              gl, hl - EPS, {}, -gl / (hl + cfg.l2) * cfg.eta)
    b = _Leaf(parent.node + "R", parent.rows[~left], parent.allowed,
              gr, hr - EPS, {}, -gr / (hr + cfg.l2) * cfg.eta)
    small, large = (a, b) if len(a.rows) < len(b.rows) else (b, a)
    _histograms(small, cuts, gh)
    large.hist = {f: parent.hist[f] - small.hist[f] for f in parent.allowed}
    return a, b


def _increment(cfg, gl, hl, gr, hr, n_left, n_right, prefix, total):
    """C++ accumulation order for all three counterfactual histories."""
    def cost(n, s, g, h):
        v = -cfg.eta * g / (h + cfg.l2)
        return v * (n * v - 2 * s)
    delta = (cost(n_left, prefix, gl, hl) + cost(n_right, total - prefix, gr, hr)
             - cost(n_left + n_right, total, gl + gr, hl + hr))
    return tuple(map(float, delta))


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
    """Two independent calculations per edge, from rows and serial histograms."""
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
    parent_shift = leaf.G * leaf.G / (leaf.H + 2 * EPS + cfg.l2) + cfg.min_gain
    for f, (thresholds, bins, _) in cuts.items():
        skip = mask or ("parent" if f not in leaf.allowed else None)
        scan = scans.pop((slot, f), None)
        _require((scan is None) == bool(skip), "scan mask", t, state, slot, f, skip)
        # LightGBM rounds each bin's Hessian-equivalent count separately.
        nr_approx, visited = 0, 0
        local_bins = bins[rows]
        gr, hr = 0., EPS
        if not skip:
            sums = np.zeros((len(thresholds) + 1, len(HISTORY)))
            np.add.at(sums, local_bins, refs[rows])
            sums = sums.cumsum(axis=0)
        for k in reversed(range(len(thresholds))):
            ids = (local_bins == k + 1)
            nr_approx += int(float(h[rows[ids]].sum()) * scale + .5)
            left = rows[local_bins <= k]
            right = rows[local_bins > k]
            row_hr = float(h[right].sum()) + EPS
            row_hl = float(h[left].sum()) + EPS
            where = (t, state, slot, f, k)
            status = skip or _filter(cfg, nr_approx, row_hr, n - nr_approx, row_hl)
            if not skip:
                gr += float(leaf.hist[f][k+1, 0])
                hr += float(leaf.hist[f][k+1, 1])
                gl, hl = leaf.G - gr, (leaf.H + 2 * EPS) - hr
                _near(hr, row_hr, where)
                _near(hl, row_hl, where)
            else:
                hl, hr = row_hl, row_hr
            raw = cost = net = error = None
            row_net = recorded_net = arithmetic_error = child = None
            delta = ()
            if status is None:
                lq, ld = terms(left, row_hl)
                rq, rd = terms(right, row_hr)
                row_raw = lq + rq - (parent_q + cfg.min_gain)
                row_delta = tuple(map(float, ld + rd - parent_dist)) if t >= 3 else (0., 0., 0.)
                row_cost = cfg.penalty / cfg.eta * max(0., row_delta[HISTORY.index(cfg.history)])
                row_net = row_raw - row_cost
                child = gl * gl / (hl + cfg.l2) + gr * gr / (hr + cfg.l2)
                raw = child - parent_shift
                delta = (_increment(cfg, gl, hl, gr, hr, len(left), len(right), sums[k], sums[-1])
                         if t >= 3 else (0., 0., 0.))
                for a, b in zip(row_delta, delta, strict=True):
                    _near(a, b, where)
                cost = cfg.penalty / cfg.eta * max(0., delta[HISTORY.index(cfg.history)])
                net = raw - cost if raw <= 0 else (child - cost) - parent_shift
                status = "raw_gain" if raw <= 0 else "penalty" if net <= 0 else "pass"
                row_status = "raw_gain" if row_raw <= 0 else "penalty" if row_net <= 0 else "pass"
                _require(status == row_status, "row sign", where, status, row_status)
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
                direct = (row_raw, row_cost, row_net) if raw is not None else ()
                for actual, value, simple in zip(map(float, scores), expected, direct, strict=True):
                    _near(actual, value, where)
                    _near(actual, simple, where)
                    error = max(error or 0., abs(actual - simple))
                    arithmetic_error = max(arithmetic_error or 0., abs(actual - value))
                if scores:
                    recorded_net = float(scores[-1])
                if status in ("left_count", "left_hess"):
                    skip = "after_break"
            pool.append(Candidate(t, state, slot, leaf.node, f, k, thresholds[k],
                                  len(left), len(right), nr_approx, hl, hr, status,
                                  raw, cost, net, delta, error, row_net, recorded_net,
                                  arithmetic_error, child, parent_shift))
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
                direct = -cfg.eta * g[ids].sum() / (h[ids].sum() + cfg.l2)
                _near(leaf.output, direct, node)
                update[ids] = leaf.output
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
        gh = np.column_stack(deriv[:2])
        G, H = map(float, gh.sum(axis=0))
        leaves = [_Leaf("root", np.arange(len(y)), set(cuts), G, H, {})]
        _histograms(leaves[0], cuts, gh)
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
                top = _check_order(result.candidates[t, leaf.node], cfg)
                recorded, f, k, score = events.take("Q")
                pair = (-1, -1) if top is None else (top.feature, top.bin_id)
                _require((int(recorded), int(f), int(k)) == (slot, *pair),
                         "queue", t, state, slot, f, k, pair)
                _near(float(score), top.net if top else 0., (t, state, slot))
                _require(float(score) == (top.recorded_net if top else 0.),
                         "queue double", t, state, slot)
                queue.append(top)
            winner = _check_order([c for c in queue if c is not None], cfg)
            _require(events.take("W") == [str(winner.leaf if winner else -1)], "winner", t, state)
            result.states.append(State(t, state, tuple(x.node for x in leaves), tuple(queue), winner))
            if winner is None:
                break
            selected.append(winner)
            parent = leaves[winner.leaf]
            children = (winner.leaf, len(leaves))
            a, b = _children(parent, winner, X, cuts, gh, cfg)
            leaves[winner.leaf] = a
            leaves.append(b)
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
