"""Local policy comparisons on *identical* verified search states for stage 055.

The incoming profile generates the trajectory. The separate penalty argument
sets the common counterfactual strength even on an unpenalized trajectory.
Keys that identify a fit (dataset, replicate and profile) belong to the caller.
"""
from dataclasses import replace
from math import isfinite

from .trace_capture import Config, HISTORY, Observation, capture
from .trace_oracle import Candidate, choose, verify

POLICIES = ("standard", "history", "zero", "shuffle")


def _profiles(config, penalty):
    if not isfinite(penalty) or penalty < 0:
        raise ValueError("Expected a finite nonnegative counterfactual strength")
    plain = replace(config, penalty=0., history="previous")
    return (plain, *(replace(config, penalty=penalty, history=name) for name in HISTORY))


def _edge(c: Candidate, profiles):
    result = dict(tree=c.tree, state=c.state, leaf=c.leaf, node=c.node,
                  feature=c.feature, bin_id=c.bin_id, threshold=c.threshold,
                  n_left=c.n_left, n_right=c.n_right, estimated_right=c.estimated_right,
                  h_left=c.h_left, h_right=c.h_right, status=c.status, raw=c.raw,
                  actual_cost=c.cost, actual_net=c.net, error=c.error,
                  direct_net=c.direct_net, recorded_net=c.recorded_net,
                  arithmetic_error=c.arithmetic_error)
    for j, (name, cfg) in enumerate(zip(POLICIES[1:], profiles[1:], strict=True)):
        delta = c.delta[j] if c.raw is not None else None
        result["delta_" + name] = delta
        result["cost_" + name] = cfg.penalty / cfg.eta * max(0., delta) if delta is not None else None
        result["net_" + name] = c.score(cfg)
    return result


def _change(base, other):
    if base is None:
        if other is not None:
            raise AssertionError("A nonnegative penalty cannot admit a split after standard stops")
        return "both_stop"
    if other is None:
        return "stop"
    if base.leaf != other.leaf:
        return "leaf"
    if base.feature != other.feature:
        return "feature"
    return "threshold" if base.bin_id != other.bin_id else "same"


def _repeat(previous_root, candidate):
    if previous_root is None or candidate is None:
        return None
    return int((candidate.feature, candidate.threshold) ==
               (previous_root.feature, previous_root.threshold))


def _fields(prefix, candidate):
    names = ("leaf", "node", "feature", "bin_id", "threshold", "raw")
    return {prefix + k: getattr(candidate, k, None) for k in names}


def _decisions(audit, profiles, n_trees):
    roots = {}
    for state in audit.states:
        t = state.tree
        previous = None
        if state.index == 0:
            # Always condition on the preceding root in the observed training
            # trajectory, never the alternative from a counterfactual state.
            previous = roots.get(t - 1)
            roots[t] = state.winner
        pool = tuple(audit.pool(state))
        base = choose(pool, profiles[0])
        ordinary_leaf = audit.candidates[t, base.node] if base else ()
        for policy, cfg in zip(POLICIES, profiles, strict=True):
            win = choose(pool, cfg)
            local = choose(ordinary_leaf, cfg)
            within = _change(base, local) if base else "unavailable"
            if within == "leaf":
                raise AssertionError("Fixed-leaf comparison crossed nodes")
            cost = (cfg.penalty / cfg.eta * max(0., win.delta[HISTORY.index(cfg.history)])
                    if win else None)
            yield dict(tree=t, state=state.index, policy=policy, eta=cfg.eta,
                       actual_leaves=audit.attempted_leaves[t - 1],
                       accepted=int(t <= n_trees), active=int(t >= 3),
                       base_stop=int(base is None), stop=int(win is None),
                       change=_change(base, win), within=within,
                       base_repeat_root=_repeat(previous, base), repeat_root=_repeat(previous, win),
                       raw_gap=base.raw - win.raw if base and win else None,
                       **_fields("base_", base), **_fields("", win),
                       cost=cost, net=win.score(cfg) if win else None)


def replay_case(X, y, config: Config, events: bytes, trees: list[dict], penalty=.5):
    """Revalidate serialized events and dump and return (edges, decisions).

    Requires only NumPy and this package, without the LightGBM ABI. None marks a
    missing score or an undefined comparison. A terminal attempt is retained.
    """
    profiles = _profiles(config, penalty)
    audit = verify(X, y, Observation(config, events, trees))
    edges = [_edge(c, profiles) for pool in audit.candidates.values() for c in pool]
    return edges, list(_decisions(audit, profiles, len(trees)))


def audit_case(X, y, config: Config, penalty=.5):
    """Capture one fit and return (Observation, list[edge], list[decision])."""
    _profiles(config, penalty)
    obs = capture(X, y, config)
    edges, decisions = replay_case(X, y, config, obs.events, obs.trees, penalty)
    return obs, edges, decisions
