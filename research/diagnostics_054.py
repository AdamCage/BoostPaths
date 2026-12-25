"""Post-run checks for 054, using frozen data, per-prefix aggregates and the ABI 1 build.

Run from the repository root with outputs/lgb-path and src on PYTHONPATH.
Only the JSON summary is written. Use --check to compare without writing.
"""
import argparse
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from boostpaths import budget_analysis as analysis
from boostpaths import holdout_data, label_budget, random_sources


ROOT = Path("results/054")
PLAN = json.loads(Path("experiments/054.json").read_bytes())
NAMES = holdout_data.TASKS + random_sources.TASKS
SAMPLE = (("approval", 0), ("haberman", 0), ("wdbc", 2))
PROBES = (("wdbc", 2, "extra", 1), ("wdbc", 2, "bag", 0),
          ("haberman", 0, "extra", 0), ("haberman", 0, "bag", 2))
METHODS = PLAN["engines"] + PLAN["defaults"] + ["logit", "constant"]


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def load_task(name):
    source = holdout_data if name in holdout_data.TASKS else random_sources
    raw = source._CACHE / f"{source._SOURCES[name].uci_id}.csv"
    if not raw.is_file():
        raise FileNotFoundError(f"Prepare the pinned 028/033 input first: {raw}")
    return source.load_task(name)


def partition(name, repeat, x, y):
    """Reconstruct by the written seed convention, independently of label_budget."""
    i = NAMES.index(name)
    seed = 54000000 + 100 * i + repeat
    tr, te = next(StratifiedShuffleSplit(n_splits=1, train_size=128, random_state=seed).split(x, y))
    folds = list(StratifiedKFold(3, shuffle=True, random_state=seed+10000).split(x[tr], y[tr]))
    np.testing.assert_array_equal(np.sort(np.r_[tr, te]), np.arange(len(y)))
    np.testing.assert_array_equal(np.sort(np.concatenate([tr[b] for a, b in folds])), np.sort(tr))
    tr_actual, te_actual, inner = label_budget.partition(i, repeat, y)
    np.testing.assert_array_equal(tr, tr_actual)
    np.testing.assert_array_equal(te, te_actual)
    for (a, v), (a_actual, v_actual) in zip(folds, inner, strict=True):
        np.testing.assert_array_equal(np.sort(np.r_[a, v]), np.arange(128))
        np.testing.assert_array_equal(a, a_actual)
        np.testing.assert_array_equal(v, v_actual)
        _require(len(np.unique(y[tr[a]])) == len(np.unique(y[tr[v]])) == 2, "Missing class")
    return tr, te, folds


def seed_for(name, repeat, draw, block):
    return 5400000 + 8192 * (4 * ((8 * NAMES.index(name) + repeat) * 5 + draw) + block)


def streams():
    """Check root seeds and simulated LightGBM 4.7.0 Config::Set derived seeds."""
    roots, streams_by_policy = [], {m: defaultdict(list) for m in ("bag", "feature", "extra")}
    for name in NAMES:
        for r in range(8):
            for s in range(5 if name in PLAN["variance_tasks"] else 1):
                for j in range(4):
                    seed = seed_for(name, r, s, j)
                    _require(seed == label_budget.model_seed(NAMES.index(name), r, s, j), "Bad seed")
                    roots.append(seed)
                    # src/io/config.cpp:264-274, include/LightGBM/utils/random.h.
                    for method in ("data", "bag", "drop", "feature", "objective", "extra"):
                        seed = (214013 * seed + 2531011) % (2**32)
                        if method in streams_by_policy:
                            value = ((seed >> 16) & 0x7fff) % 32767
                            streams_by_policy[method][value].append((name, j))
    gap = int(np.diff(sorted(roots)).min())
    _require(gap >= 8192, "Overlapping root seed ranges")
    out = {}
    for method, groups in streams_by_policy.items():
        out[method] = dict(unique=len(groups),
                           collisions_within_task=sum(len(set(n for n, _ in v)) != len(v)
                                                      for v in groups.values()),
                           collisions_within_stage=sum(len(set(j for _, j in v)) != len(v)
                                                       for v in groups.values()))
    return dict(root_ids_per_random_method=len(roots), minimum_gap=gap, internal=out)


def group_ids(name, x):
    """Group by the four capacities or by the eight symmetries of a square."""
    if name == "auction":
        return [tuple(row) for row in x[:, :4]]
    if name != "tictactoe":
        raise ValueError(name)
    indicators = x.reshape(-1, 9, 3)
    _require((indicators.sum(axis=2) == 1).all(), "Bad board indicators")
    boards = indicators.argmax(axis=2).reshape(-1, 3, 3)
    return [min(tuple(np.rot90(t, k).ravel()) for t in (p, np.fliplr(p)) for k in range(4))
            for p in boards]


def overlap(name):
    x, y = load_task(name)
    groups = group_ids(name, x)
    rows = []
    for repeat in range(8):
        tr, te, _ = partition(name, repeat, x, y)
        train = {groups[i] for i in tr}
        test = {groups[i] for i in te}
        rows.append(dict(repeat=repeat, train_groups=len(train), test_groups=len(test),
                         shared_groups=len(train & test), test_size=len(te),
                         test_in_seen_groups=sum(groups[i] in train for i in te)))
    total = sum(r["test_size"] for r in rows)
    shared = sum(r["test_in_seen_groups"] for r in rows)
    return dict(profiles=len(x), groups=len(set(groups)), test_assignments=total,
                seen_group_assignments=shared, fraction=shared/total, splits=rows)


def expected_choice(rows, method, draw, cap):
    """Flatten every eligible candidate before selecting. No test score in the key."""
    options = PLAN["portfolio"] if method == "portfolio" else [method]
    candidates = []
    for priority, m in enumerate(options):
        s = draw if m in PLAN["random"] else 0
        row = rows[s, m]
        if m in PLAN["engines"]:
            params = [t for t in PLAN["steps"] if t <= cap]
        elif m == "logit":
            params = PLAN["logit_C"]
        else:
            params = [row["tree_count"]]
        for j, p in enumerate(params):
            score = row["cv"][j] if row["cv"] else None
            candidates.append((score, priority, j, p, row))
    cv, _, j, param, row = min(candidates, key=lambda a: a[:3])
    return dict(method=method, fitted=row["method"], param=param, actual=min(param, row["tree_count"]),
                cv=cv, reused=int(row["draw"] != draw),
                **{k: row[k][j] for k in ("logloss", "brier", "auc", "constant")})


def check_block(name, repeat, block, x, y):
    tr, te, folds = partition(name, repeat, x, y)
    digest = sha256(tr.astype("<i8").tobytes()).hexdigest()
    ndraws = 5 if name in PLAN["variance_tasks"] else 1
    expected = {(s, m) for s in range(ndraws) for m in (PLAN["random"] if s else METHODS)}
    by_id = {(row["draw"], row["method"]): row for row in block}
    _require(len(block) == len(expected) and set(by_id) == expected, "Unpaired trajectories")
    panel = 28 if name in holdout_data.TASKS else 33
    for (s, m), row in by_id.items():
        meta = dict(task=name, repeat=repeat, panel=panel, train_n=128, label_budget=128,
                    n_positive=int(y[tr].sum()), n_eval=len(te), train_hash=digest,
                    model_seed=seed_for(name, repeat, s, 3))
        _require(all(row[k] == v for k, v in meta.items()), f"Metadata: {name}-{repeat} {s} {m}")
    p = (int(y[tr].sum()) + .5) / 129
    const = by_id[0, "constant"]
    np.testing.assert_allclose([const[k][0] for k in ("logloss", "brier", "auc", "constant")],
                               [-(y[te]*np.log(p)+(1-y[te])*np.log1p(-p)).mean(),
                                np.mean((y[te]-p)**2), .5, 1], atol=1e-12, rtol=0.)
    choices = []
    for draw in range(ndraws):
        for cap in ([640] if draw else PLAN["caps"]):
            for method in [*METHODS, "portfolio"]:
                choices.append(dict(task=name, panel=panel, repeat=repeat, draw=draw, cap=cap,
                                    **expected_choice(by_id, method, draw, cap)))
    _require(choices == list(analysis.decisions(block)), f"Choice mismatch: {name}-{repeat}")
    return choices, (tr, te, folds)


def probe(name, repeat, method, draw, block, x, y, split):
    """Refit four folds, compare tree prefixes to two native reconstructions."""
    import lightgbm as lgb

    tr, te, folds = split
    row = next(r for r in block if r["method"] == method and r["draw"] == draw)
    steps = PLAN["steps"]
    params = dict(objective="binary", boost_from_average=True, learning_rate=.07, max_depth=4,
                  num_leaves=16, max_bin=64, min_data_in_leaf=10, min_sum_hessian_in_leaf=1.,
                  lambda_l2=3., num_threads=1, force_col_wise=True, deterministic=True,
                  verbosity=-1, use_missing=False, zero_as_missing=False, is_enable_sparse=False,
                  enable_bundle=False)
    params.update({"extra": dict(extra_trees=True), "bag": dict(bagging_fraction=.75, bagging_freq=1)}[method])

    def fit(ids, stage, attempts):
        return lgb.train(dict(params, seed=seed_for(name, repeat, draw, stage)),
                         lgb.Dataset(x[ids], label=y[ids]), num_boost_round=attempts,
                         keep_training_booster=True)

    def predict(model, query, **args):
        return model.predict(x[query], raw_score=True, num_threads=1, **args)

    def path(model, query):
        return np.column_stack([predict(model, query, num_iteration=t) for t in steps])

    def loss(labels, margins):
        return (np.logaddexp(0., margins) - labels[:, None]*margins).mean(axis=0)

    oof = np.full((128, len(steps)), np.nan)
    for k, (a, v) in enumerate(folds):
        oof[v] = path(fit(tr[a], k, 1280), tr[v])
    np.testing.assert_array_equal(loss(y[tr], oof), row["cv"])
    model = fit(tr, 3, 1280)
    n = model.current_iteration()
    _require(n == row["tree_count"], "Unexpected stored tree count")
    full = path(model, te)
    np.testing.assert_array_equal(loss(y[te], full), row["logloss"])
    np.testing.assert_array_equal(((expit(full)-y[te, None])**2).mean(axis=0), row["brier"])
    np.testing.assert_array_equal([roc_auc_score(y[te], z) for z in full.T], row["auc"])
    np.testing.assert_array_equal((np.ptp(full, axis=0) == 0).astype(int), row["constant"])
    cumulative = np.column_stack([predict(model, te, start_iteration=j, num_iteration=1)
                                  for j in range(n)]).cumsum(axis=1)
    trace = cumulative[:, np.minimum(steps, n)-1]
    np.testing.assert_array_equal(full, trace)
    restored = np.column_stack([predict(lgb.Booster(model_str=model.model_to_string(num_iteration=t)), te)
                                for t in steps])
    np.testing.assert_array_equal(full, restored)
    short = fit(tr, 3, 640)
    short_z = predict(short, te)
    j = steps.index(640)
    return dict(task=name, repeat=repeat, method=method, draw=draw, prefixes=len(steps),
                trees_after_1280=n, trees_at_prefix_640=min(n, 640),
                trees_after_640=short.current_iteration(),
                max_trace_error=float(np.abs(full-trace).max()),
                max_serialization_error=float(np.abs(full-restored).max()),
                short_minus_prefix_loss=float(loss(y[te], short_z[:, None])[0]-row["logloss"][j]),
                max_short_margin_difference=float(np.abs(short_z-full[:, j]).max()))


def read_blocks(folder, keys):
    if folder:
        meta = json.loads((folder/"run.json").read_bytes())
        blocks = {k: json.loads((folder/f"{k[0]}-{k[1]}.json").read_bytes()) for k in keys}
    else:
        meta = json.loads((ROOT/"manifest.json").read_bytes())
        for name in ("prefixes.jsonl.gz", "choices.csv"):
            _require(sha256((ROOT/name).read_bytes()).hexdigest() == meta["artifacts"][name],
                     f"Changed input {name}")
        blocks = {}
        with gzip.open(ROOT/"prefixes.jsonl.gz", "rt", encoding="utf-8") as file:
            for line in file:
                block = json.loads(line)
                key = (block[0]["task"], block[0]["repeat"])
                if key in keys:
                    _require(key not in blocks, f"Duplicate block {key}")
                    blocks[key] = block
    _require(meta["inputs"] == label_budget.inputs(), "Changed 054 inputs")
    _require(meta["environment"] == label_budget.environment(), "Different environment or binary")
    _require(set(blocks) == set(keys), "Incomplete prefix tables")
    return blocks


def audit(folder=None, all_blocks=False):
    requested = set(SAMPLE)
    keys = [(name, r) for name in NAMES for r in range(8) if all_blocks or (name, r) in requested]
    blocks = read_blocks(folder, keys)
    cases, choices = [], []
    previous = None
    for name, repeat in keys:
        if name != previous:
            x, y = load_task(name)
            previous = name
        rows = blocks[name, repeat]
        selected, split = check_block(name, repeat, rows, x, y)
        choices.extend(selected)
        for task, r, method, draw in PROBES:
            if (task, r) == (name, repeat):
                cases.append(probe(name, repeat, method, draw, rows, x, y, split))
    if not folder:
        with (ROOT/"choices.csv").open(encoding="utf-8", newline="") as file:
            recorded = [row for row in csv.DictReader(file) if (row["task"], int(row["repeat"])) in blocks]
        _require(recorded == [{k: "" if v is None else str(v) for k, v in row.items()} for row in choices],
                 "Recorded choices do not match independently selected candidates")
    return dict(stage=54, check="all" if all_blocks else "sample", splits=len(keys),
                raw_rows=sum(map(len, blocks.values())), decisions=len(choices),
                portfolio_decisions=sum(c["method"] == "portfolio" for c in choices),
                refitted_prefixes=sum(r["prefixes"] for r in cases), probes=cases,
                seeds=streams(), overlap={t: overlap(t) for t in ("auction", "tictactoe")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-runs", type=Path, help="Checkpoint folder instead of results/054")
    parser.add_argument("--all", action="store_true", help="Check all allocations and decisions")
    parser.add_argument("--out", type=Path, default=ROOT/"diagnostics.json")
    parser.add_argument("--check", action="store_true", help="Compare the existing JSON without writing")
    args = parser.parse_args()
    data = audit(args.from_runs, args.all)
    text = (json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()
    if args.check:
        _require(text == args.out.read_bytes(), "Diagnostics differ")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(text)
    print(json.dumps({k: v for k, v in data.items() if isinstance(v, (int, str))}))


if __name__ == "__main__":
    main()
