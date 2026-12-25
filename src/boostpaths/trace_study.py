"""055. Compare four split policies on each realized LightGBM search state.

run requires the isolated trace build. verify reconstructs all calculations from
the stored observations and the design generator, without importing LightGBM.
"""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict
import gzip
import io
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .trace_capture import Config, Observation
from .trace_decisions import POLICIES, audit_case, replay_case

STRENGTH = .5
RAW = "observations.jsonl.gz"
GROUPS = {
    "trace_policy.csv": ("policy",),
    "trace_world_policy.csv": ("world", "policy"),
    "trace_source_policy.csv": ("source", "policy"),
    "trace_world_source_policy.csv": ("world", "source", "policy"),
}
FILES = (RAW, "edges.csv.gz", "decisions.csv.gz", "trace_fits.csv", *GROUPS)
STATUS = ("depth", "size", "parent", "after_break", "right_count", "right_hess",
          "left_count", "left_hess", "raw_gain", "penalty", "pass")


def _cases():
    from .mechanism_design import WORLDS, sample

    for world in WORLDS:
        for repeat in range(2):
            X, y, _, _ = sample(world, repeat)
            X, y = np.asarray(X), np.asarray(y)
            if X.shape != (128, 8) or y.shape != (128,):
                raise ValueError(f"Unexpected training shape for {world} {repeat}")
            for source in POLICIES:
                history = source if source in ("zero", "shuffle") else "previous"
                config = Config(rounds=12, seed=55000 + repeat, leaves=5, depth=3, bins=12,
                                min_data=10, min_hess=1., history=history,
                                penalty=0. if source == "standard" else STRENGTH)
                yield dict(world=world, repeat=repeat, source=source), X, y, config


def _fraction(n, d):
    return n / d if d else None


def _summary(rows):
    # One row per (fit, state) in this policy. A rejected final attempt can still
    # contain an eligible standard split. It increases attempts but not trees.
    by_fit = defaultdict(list)
    for r in rows:
        by_fit[r["world"], r["repeat"], r["source"]].append(r)
    attempted = [r for r in rows if r["state"] == 0]
    trees = [r for r in attempted if r["accepted"]]
    leaves = sum(r["actual_leaves"] for r in trees)
    active = [r for r in rows if r["active"]]
    eligible = [r for r in active if not r["base_stop"]]
    n = len(eligible)
    outcomes = Counter(r["change"] for r in eligible)
    fixed = Counter(r["within"] for r in eligible)
    common = [r for r in eligible if not r["stop"]]
    roots = [r for r in common if r["state"] == 0]
    first = [r for r in rows if r["tree"] == 2 and r["state"] == 0
             and not r["base_stop"] and not r["stop"]]
    repeats = sum(r["repeat_root"] for r in roots)
    base_repeats = sum(r["base_repeat_root"] for r in roots)
    gaps = [r["raw_gap"] for r in common]
    changed_gaps = [r["raw_gap"] for r in common if r["change"] != "same"]
    # Equal weight per nonempty trajectory complements the pooled state rate.
    rates = []
    for fit in by_fit.values():
        flags = [int(r["change"] != "same") for r in fit if r["active"] and not r["base_stop"]]
        if flags:
            rates.append(mean(flags))
    if (sum(outcomes[k] for k in ("same", "stop", "leaf", "feature", "threshold")) != n
            or sum(fixed[k] for k in ("same", "stop", "feature", "threshold")) != n):
        raise ValueError("Invalid change classification")
    return dict(
        histories=len({k[1] for k in by_fit}), world_histories=len({k[:2] for k in by_fit}),
        fits=len(by_fit), attempts=len(attempted),
        trees=len(trees), leaves=leaves, leaves_per_tree=_fraction(leaves, len(trees)),
        leaves_per_fit=_fraction(leaves, len(by_fit)), active_states=len(active),
        base_stops=len(active) - n, states=n,
        states_rejected_tree=sum(1 - r["accepted"] for r in eligible),
        same=outcomes["same"], changed=n - outcomes["same"], leaf=outcomes["leaf"],
        threshold=outcomes["threshold"], feature=outcomes["feature"], stop=outcomes["stop"],
        change_rate=_fraction(n - outcomes["same"], n),
        fits_with_states=len(rates), mean_fit_change_rate=mean(rates) if rates else None,
        within_same=fixed["same"], within_threshold=fixed["threshold"],
        within_feature=fixed["feature"], within_stop=fixed["stop"],
        within_change_rate=_fraction(n - fixed["same"], n),
        roots=len(roots), base_repeat_root=base_repeats, repeat_root=repeats,
        base_repeat_rate=_fraction(base_repeats, len(roots)),
        repeat_rate=_fraction(repeats, len(roots)),
        first_roots=len(first), first_base_repeat_root=sum(r["base_repeat_root"] for r in first),
        first_repeat_root=sum(r["repeat_root"] for r in first),
        root_stops=sum(r["stop"] for r in eligible if r["state"] == 0),
        common_splits=len(common), raw_gap_mean=mean(gaps) if gaps else None,
        raw_gap_max=max(gaps, default=None), changed_splits=len(changed_gaps),
        raw_gap_changed_mean=mean(changed_gaps) if changed_gaps else None,
    )


def summarize(decisions, keys):
    grouped = defaultdict(list)
    for row in decisions:
        grouped[tuple(row[k] for k in keys)].append(row)
    return [{**dict(zip(keys, key, strict=True)), **_summary(rows)} for key, rows in grouped.items()]


def _ties(edges, actual):
    """Count exact ties and changes between row and native arithmetic orders."""
    passing = defaultdict(list)
    for edge in edges:
        if edge["status"] == "pass":
            passing[edge["tree"], edge["node"]].append(edge)
    def best(pool, key):
        return max(pool, key=lambda e: (e[key], -e["feature"], -e["leaf"], e["bin_id"]))

    ties, altered = [], []
    queue_positive = queue_changes = state_changes = 0
    for group in passing.values():
        direct, engine = best(group, "direct_net"), best(group, "recorded_net")
        if direct is not engine:
            altered.append((direct, engine))
    for row in actual:
        if row["state"] == 0:
            nodes = {"root"}
        pool = [e for node in nodes for e in passing[row["tree"], node]]
        if bool(pool) != (not row["stop"]):
            raise ValueError("Inconsistent reconstructed queue")
        if pool:
            top = best(pool, "recorded_net")
            state_changes += int(top is not best(pool, "direct_net"))
            for name in nodes:
                options = passing[row["tree"], name]
                if options:
                    queue_positive += 1
                    queue_changes += int(best(options, "recorded_net") is not best(options, "direct_net"))
            if sum(e["recorded_net"] == top["recorded_net"] for e in pool) > 1:
                ties.append((row["tree"], row["state"]))
            node = row["node"]
            nodes.remove(node)
            nodes.update((node + "L", node + "R"))
    # Within one node, cuts of the same feature are nested. Equal row counts
    # therefore imply equal partitions even when the bin boundaries differ.
    same = sum(a["feature"] == b["feature"] and a["n_left"] == b["n_left"]
               for a, b in altered)
    return dict(tied_states=len(ties), first_tie_tree=ties[0][0] if ties else None,
                first_tie_state=ties[0][1] if ties else None,
                positive_nodes=sum(bool(g) for g in passing.values()),
                node_order_changes=len(altered), same_partition=same,
                direct_equal=sum(a["direct_net"] == b["direct_net"] for a, b in altered),
                symmetric_cuts=sum(a["threshold"] == -b["threshold"] for a, b in altered),
                queue_positive=queue_positive, queue_order_changes=queue_changes,
                state_order_changes=state_changes,
                max_order_gap=max((b["recorded_net"] - a["recorded_net"] for a, b in altered),
                                  default=None))


def _fit(meta, X, y, obs, edges, decisions):
    counts = Counter(e["status"] for e in edges)
    if counts.keys() - set(STATUS):
        raise ValueError("Unknown threshold status")
    checked = [e for e in edges if e["error"] is not None]
    actual = [r for r in decisions if r["policy"] == meta["source"]]
    trees = [t["num_leaves"] for t in obs.trees]
    if sum(trees) - len(trees) != sum(1 - r["stop"] for r in actual):
        raise ValueError("Actual split count does not match model")
    if len(decisions) != len(POLICIES) * len(actual):
        raise ValueError("Missing state-policy decisions")
    return dict(**meta, train_n=len(X), n_positive=int(y.sum()), seed=obs.config.seed,
                attempts=sum(r["state"] == 0 for r in actual), trees=len(trees),
                leaves=sum(trees), splits=sum(trees) - len(trees), all_states=len(actual),
                edges=len(edges), visited=edges_visited(counts), scored=len(checked),
                max_error=max((e["error"] for e in checked), default=None),
                max_arithmetic_error=max((e["arithmetic_error"] for e in checked), default=None),
                rounded_count_diff=sum(e["n_right"] != e["estimated_right"] for e in checked),
                **_ties(edges, actual),
                **{"filter_" + name: counts[name] for name in STATUS})


def edges_visited(counts):
    return sum(counts[k] for k in STATUS if k not in ("depth", "size", "parent", "after_break"))


def _csv(rows):
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("ascii")


def _records(data):
    with gzip.GzipFile(fileobj=io.BytesIO(data), mode="rb") as stream:
        for line in stream:
            yield json.loads(line)


def _calculate(saved=None):
    """Keep the large candidate table compressed between fits."""
    records = None if saved is None else _records(saved)
    raw, edge_buffer = io.BytesIO(), io.BytesIO()
    fits, all_decisions = [], []
    with (gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, compresslevel=6) as observations,
          gzip.GzipFile(fileobj=edge_buffer, mode="wb", mtime=0, compresslevel=6) as table):
        for meta, X, y, cfg in _cases():
            spec = dict(**meta, config=asdict(cfg), X=X.tolist(), y=y.tolist())
            if records is None:
                obs, edges, decisions = audit_case(X, y, cfg, STRENGTH)
            else:
                record = next(records, None)
                if record is None or any(record[k] != v for k, v in spec.items()):
                    raise ValueError(f"Missing observation or design mismatch at {meta}")
                obs = Observation(cfg, record["events"].encode("ascii"), record["trees"])
                edges, decisions = replay_case(X, y, cfg, obs.events, obs.trees, STRENGTH)
            record = dict(**spec, events=obs.events.decode("ascii"), trees=obs.trees)
            line = json.dumps(record, separators=(",", ":"), allow_nan=False)
            observations.write((line + "\n").encode("ascii"))
            chunk = _csv([{**meta, **e} for e in edges])
            table.write(chunk.partition(b"\n")[2] if fits else chunk)
            fits.append(_fit(meta, X, y, obs, edges, decisions))
            all_decisions.extend({**meta, **r} for r in decisions)
        if records is not None and next(records, None) is not None:
            raise ValueError("Unexpected extra observation")
    return {
        RAW: raw.getvalue(),
        "edges.csv.gz": edge_buffer.getvalue(),
        "decisions.csv.gz": gzip.compress(_csv(all_decisions), compresslevel=6, mtime=0),
        "trace_fits.csv": _csv(fits),
        **{name: _csv(summarize(all_decisions, keys)) for name, keys in GROUPS.items()},
    }


def run(out: Path):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        if (out / name).exists():
            raise FileExistsError(out / name)
    for name, data in _calculate().items():
        with (out / name).open("xb") as stream:
            stream.write(data)


def verify(out: Path):
    out = Path(out)
    for name, expected in _calculate((out / RAW).read_bytes()).items():
        actual = (out / name).read_bytes()
        if name.endswith(".gz"):
            # Compare uncompressed bytes, independent of zlib and OS headers.
            actual, expected = gzip.decompress(actual), gzip.decompress(expected)
        if actual != expected:
            raise ValueError(f"Trace replay differs for {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    (run if args.action == "run" else verify)(args.out)
    print(args.action, *FILES)


if __name__ == "__main__":
    main()
