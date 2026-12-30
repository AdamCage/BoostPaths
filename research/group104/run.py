"""104. Matched field-wise smoothing controls, using the explanation design of 101."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import copy
from hashlib import sha256
import gzip
import json
from pathlib import Path

from research.holdout100 import bench, panel
from research.external101 import run as match
from boostpaths.group_tail import GroupTailBoost, group_agreement, smooth_groups
from boostpaths.retention import agreement, retention, select_rows, smooth
from boostpaths.tail import TailBoost
import numpy as np
import pandas as pd

OUT = Path("results/104")
ARCHIVE = OUT/"runs.jsonl.gz"
PROTOCOL = OUT/"protocol.json"
ARMS = ("raw", "columns", "uniform", "fields")
SEEDS = match.SEEDS
SCORES = ("logloss", "brier", "auc", "fraction90", "top3", "mask_win",
          "exact_fraction90", "exact_top3")
encode = bench.previous._json
digest = bench.run.digest


def setup(training):
    local = [Path("research/group104")/n for n in ("run.py", "plan.md")]
    local.append(Path("src/boostpaths/group_tail.py"))
    return dict(tasks=list(panel.tasks()), arms=list(ARMS), seeds=list(SEEDS),
                protocol101=match.locked(training)[1],
                files={p.as_posix(): bench.previous._source_hash(p) for p in local})


def duplicate(raw):
    """The two smoothing operators only reassign tree tables and path intercepts."""
    m = copy(raw)
    m.estimators_ = []
    for path in raw.estimators_:
        fitted = copy(path)
        fitted.steps_ = []
        for step in path.steps_:
            s = copy(step)
            s.tree = copy(step.tree)
            fitted.steps_.append(s)
        m.estimators_.append(fitted)
    return m


def candidates(raw, x, groups):
    rows = select_rows(x)
    yield "raw", raw, np.ones(groups.max()+1)
    parts = raw.estimators_
    column_keep = retention(*agreement(parts, rows), 0., .05)
    model = duplicate(raw)
    smooth(model.estimators_, rows, column_keep)
    yield "columns", model, column_keep
    field_keep = retention(*group_agreement(parts, rows, groups), 0., .05)
    for name in ("uniform", "fields"):
        model = duplicate(raw)
        keep = field_keep if name == "fields" else np.full_like(field_keep, field_keep.mean())
        smooth_groups(model.estimators_, rows, groups, keep)
        yield name, model, keep


def fit(job):
    task, seed, replay = job
    d = panel.load_design(task, SEEDS[0])
    x, y, test, yt, groups = d.x, d.y, d.test, d.yt, d.groups
    train, val = match.split(x, y, seed)
    if len(train) > 16384:
        raise ValueError("This ablation requires active smoothing")
    raw = TailBoost(random_state=seed, shrink=0.).fit(x, y, validation_indices=val)
    rows = []
    for arm, model, keep in candidates(raw, x, groups):
        if replay and arm == "fields":
            model = GroupTailBoost(random_state=seed).fit(x, y, validation_indices=val, groups=groups)
            np.testing.assert_array_equal(model.retention_, keep)
        logits = model.decision_function(test)
        explanation = match.collect(task, seed, "tail", model, x, y, test, groups)
        rows.append(dict(task=task, seed=seed, model="tail", arm=arm,
                         features=x.shape[1], n_test=len(yt), categorical=bool(len(d.cat_features)),
                         keep=float(keep.mean()), raw_hash=digest(logits), explain=explanation,
                         data_hash=digest(x, y, test, yt), split_hash=digest(train, val),
                         **bench.previous.metrics(logits, yt)))
    return rows


def controls():
    out = {}
    for folder in (bench.ROOT, match.ROOT):
        path = folder / "runs.jsonl.gz"
        saved = json.loads((folder/"checksums.json").read_bytes())[path.name]
        if sha256(path.read_bytes()).hexdigest() != saved:
            raise ValueError("Changed source archive")
        with gzip.open(path, "rt", encoding="utf-8") as file:
            for r in map(json.loads, file):
                if r["model"] == "tail" and r["seed"] in SEEDS:
                    out[r["task"], r["seed"]] = r
    return out


def tables(rows):
    source = controls()
    if set(source) != {(t, s) for t in panel.tasks() for s in SEEDS}:
        raise ValueError("Incomplete prior coverage")
    lookup = {(r["task"], r["seed"], r["arm"]): r for r in rows}
    if set(lookup) != {(*key, arm) for key in source for arm in ARMS} or len(rows) != len(lookup):
        raise ValueError("Unpaired conditions")
    for key, base in source.items():
        for arm in ARMS:
            r = lookup[(*key, arm)]
            if (r["explain"]["design_hash"] != base["explain"]["design_hash"]
                    or r["explain"]["raw_hash"] != r["raw_hash"]
                    or any(r[k] != base[k] for k in ("data_hash", "split_hash"))):
                raise ValueError("Changed design or data")
            if arm == "columns" and (r["raw_hash"] != base["raw_hash"] or r["explain"] != base["explain"]):
                raise ValueError(f"Original estimator mismatch for {key}")
        if base["features"] == base["explain"]["groups"]:
            if lookup[(*key, "fields")]["raw_hash"] != base["raw_hash"]:
                raise ValueError("Singleton fields differ")
    records = []
    for task in panel.tasks():
        for arm in ARMS:
            pair = [lookup[(task, s, arm)] for s in SEEDS]
            scores = match.pair(*pair)
            rec = dict(task=task, arm=arm, categorical=pair[0]["categorical"])
            for name in (*SCORES, "keep"):
                rec[name] = scores[name] if name in scores else np.mean([r[name] for r in pair])
            records.append(rec)
    tasks = pd.DataFrame(records)
    means = []
    for name, part in (("all", tasks), ("categorical", tasks[tasks.categorical])):
        table = part.groupby("arm", as_index=False)[list(SCORES)].mean()
        means.append(table.assign(group=name, tasks=part.task.nunique()))
    return dict(tasks=tasks, means=pd.concat(means, ignore_index=True))


def compute(workers, replay):
    tasks = sorted(panel.tasks(), key=lambda t: -panel.metadata(t)["rows"])
    jobs = [(t, s, replay) for t in tasks for s in SEEDS]
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(fit, j) for j in jobs]
        for i, done in enumerate(as_completed(futures)):
            r = done.result()[0]
            print(i+1, len(jobs), r["task"], r["seed"], flush=True)
        return [r for f in futures for r in f.result()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for arg in ("freeze", "build", "replay", "report"):
        mode.add_argument("--"+arg, action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    signature = setup(args.build or args.replay or args.freeze)
    if args.freeze:
        OUT.mkdir(exist_ok=True, parents=True)
        with PROTOCOL.open("xb") as file:
            file.write(encode(signature))
        return
    if json.loads(PROTOCOL.read_bytes()) != signature:
        raise ValueError("Protocol changed")
    if args.build:
        if ARCHIVE.exists():
            raise FileExistsError("Use --replay to verify a completed run")
        rows = compute(args.workers, False)
        if signature != setup(True):
            raise ValueError("Changed sources")
        ARCHIVE.write_bytes(gzip.compress(b"".join(map(encode, rows)), mtime=0))
    else:
        with gzip.open(ARCHIVE, "rt", encoding="utf-8") as file:
            rows = list(map(json.loads, file))
        if args.replay and compute(args.workers, True) != rows:
            raise ValueError("Replay mismatch")
    if args.build and not (match.ROOT/"checksums.json").is_file():
        print("Fits saved. Use --report when 101 is complete.")
        return
    result = tables(rows)
    for key, table in result.items():
        blob = table.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        path = OUT/(key+".csv")
        if args.build or args.report:
            path.write_bytes(blob)
        elif blob != path.read_bytes():
            raise ValueError("Changed table")
    print(result["means"].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
