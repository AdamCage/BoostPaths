"""Post hoc label and task sensitivity, preserving the original 143 archive."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from decimal import Decimal
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path

# Configure numerical thread limits before importing NumPy.
from research.confirm143 import bench, part_a, stats
import numpy as np
import pandas as pd


ROOT = Path("results/153")
TASK = "sebudget"
CHANGED = (909, 1765)
OMIT = (
    "sebudget", "grinnell", "panes", "hurdat24", "wilms730", "denguegeo",
    "schoolmmr", "tourfrance", "cuphome", "aircredit", "cetastatus", "tatebuy",
    "plbooks", "rarevote", "trail100", "weighin",
)
TABLES = ("decision", "predictive", "effects")
PROTOCOL = "protocol.json"
LOG = "runs.jsonl.gz"
CHECKS = "checksums.json"
CSV = [f"{name}.csv" for name in (*TABLES, "sebudget")]
FILES = (PROTOCOL, LOG, *CSV)
SOURCES = ("research/sensitivity153/plan.md", "research/sensitivity153/run.py",
           "research/confirm143/audit_a.md", "research/confirm143/audit_b.md")


def exact_labels(raw):
    """Map original predictor-row indices to decimal next-year labels."""
    data = {}
    for i, row in enumerate(csv.DictReader(io.StringIO(raw.decode("utf8")))):
        key = row["municipality"], int(row["year"])
        if key in data:
            raise ValueError("Duplicate municipality and year")
        e, r, g = (Decimal(row[k]) for k in ("expenditures", "revenues", "grants"))
        if not all(v.is_finite() for v in (e, r, g)):
            raise ValueError("Non-finite amount")
        data[key] = i, int(e > r+g)
    return {i: data[unit, year+1][1] for (unit, year), (i, _) in data.items()
            if (unit, year+1) in data}


def compare_labels(ids, before, exact):
    if len(exact) != len(ids) or set(ids) != set(exact):
        raise ValueError("Inconsistent source row IDs")
    after = np.array([exact[i] for i in ids], dtype=np.int8)
    changes = ids[before != after]
    if (tuple(sorted(changes)) != CHANGED or not np.all(before[before != after] == 1)
            or not np.all(after[before != after] == 0) or int(after.sum()) != 876):
        raise ValueError("Unexpected decimal correction")
    return after


def prepare(outer, previous, exact):
    """Keep 143's verified outer matrices and rerun all label-dependent steps."""
    base, numeric, _ = bench.prepare(TASK, outer, False)
    d = part_a.load_design(TASK, outer)
    x, old, test, oldt, groups, _ = numeric
    ids = np.r_[d.tr_rows, d.test_rows]
    before = np.r_[old, oldt]
    if (base != previous or base["rows_hash"] != bench.digest(d.tr_rows, d.test_rows)
            or base["data_hash"] != bench.digest(d.x, d.y, d.test, d.yt)
            or base["groups_hash"] != bench.digest(d.groups)):
        raise ValueError("Changed original design")
    after = compare_labels(ids, before, exact)
    y, yt = after[:len(old)], after[len(old):]
    if any(not np.array_equal(np.unique(v), [0, 1]) for v in (y, yt)):
        raise ValueError("Single-class outer split")
    splits = {j: bench.previous.split(x, y, j) for s in bench.slots(outer) for j in bench.seeds(s)}
    for tr, val in splits.values():
        if (not np.array_equal(tr, np.setdiff1d(np.arange(len(y)), val))
                or len(tr)+len(val) != len(y)
                or any(not np.array_equal(np.unique(y[a]), [0, 1]) for a in (tr, val))):
            raise ValueError("Invalid corrected inner split")
    report = bench.match.profile(x, y, test, bench.match.design(TASK, x, test, groups))
    meta = dict(base, **report, data_hash=bench.digest(x, y, test, yt),
                native_hash=bench.origin.matched._native_hash(
                    d.native_train, y, d.native_test, yt, d.cat_features),
                splits={str(j): bench.digest(*pair) for j, pair in splits.items()},
                counts={str(j): list(map(len, pair)) for j, pair in splits.items()})
    record = dict(rows_hash=base["rows_hash"], features_hash=bench.digest(x, test, groups),
                  before=bench.digest(old, oldt), after=bench.digest(y, yt),
                  train_changes=int(np.sum(y != old)), test_changes=int(np.sum(yt != oldt)),
                  split_changes=sum(base["splits"][k] != v for k, v in meta["splits"].items()))
    return meta, (x, y, test, yt, groups, splits), record


def registration(training):
    parent, parent_stamp = bench.locked(training)
    parent_sums = bench.checksums()
    if (parent_sums[PROTOCOL] != parent_stamp or
            parent_sums != json.loads((bench.ROOT/CHECKS).read_bytes())):
        raise ValueError("143 archive mismatch")
    source = part_a._SOURCES[TASK]
    raw = part_a._bytes(source)
    exact = exact_labels(raw)
    metas, numeric, labels = {}, {}, {}
    for outer in bench.OUTERS:
        meta, data, changes = prepare(outer, parent["splits"][TASK][str(outer)], exact)
        bench.validate_design(meta, TASK, outer, parent)
        metas[str(outer)], numeric[outer], labels[str(outer)] = meta, data, changes
    if ([v["test_changes"] for v in labels.values()] != [0, 0, 1]
            or len(parent["tasks"]) != 34 or len(set(OMIT)) != 16
            or not set(OMIT) < set(parent["tasks"]) or TASK not in OMIT):
        raise ValueError("Unexpected scenario")
    protocol = dict(tasks=[TASK], methods=list(bench.METHODS), workers=2,
                    splits={TASK: metas}, labels=labels, corrected_source_indices=list(CHANGED),
                    parent=parent_sums, excluded=list(OMIT), environment=bench.environment(),
                    source=dict(url=source.url, sha256=sha256(raw).hexdigest()),
                    files={p: bench.previous._source_hash(Path(p)) for p in SOURCES},
                    parent_files=parent["files"])
    return protocol, numeric, parent["tasks"]


def serialize(record):
    return (json.dumps(record, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()


def locked(training):
    protocol, data, tasks = registration(training)
    raw = (ROOT/PROTOCOL).read_bytes()
    if raw != serialize(protocol):
        raise ValueError("Changed protocol, data, labels, environment or code")
    return protocol, sha256(raw).hexdigest(), data, tasks


def execute(protocol, stamp, data):
    keys = bench.keys(protocol)
    with ProcessPoolExecutor(max_workers=2, initializer=bench.warm) as pool:
        jobs = [pool.submit(bench.measure, key, data[key[1]],
                            protocol["splits"][TASK][str(key[1])], stamp) for key in keys]
        rows = [job.result() for job in jobs]
    bench.audit(rows, protocol, stamp)
    return rows


def replace_task(original, fixed, tasks):
    def key(r):
        return r["task"], r["outer"], r["seed"], r["model"]

    if ([key(r) for r in fixed] != bench.keys(dict(tasks=[TASK]))
            or [key(r) for r in original] != bench.keys(dict(tasks=tasks))):
        raise ValueError("Incomplete, duplicated or misaligned runs")
    updates = {key(r): r for r in fixed}
    return [updates[key(r)] if r["task"] == TASK else r for r in original]


def csv_bytes(frame):
    return frame.to_csv(index=False, lineterminator="\n").encode()


def summaries(fixed, tasks):
    original = bench.read()
    decimal = replace_task(original, fixed, tasks)
    keep = [t for t in tasks if t not in OMIT]
    reduced = [r for r in original if r["task"] in keep]
    pieces = {name: [] for name in (*TABLES, TASK)}
    for label, records, panel in (("original", original, tasks), ("decimal", decimal, tasks),
                                   ("restricted", reduced, keep)):
        tables = stats.tables(records, panel)
        if label == "original":
            for name, frame in tables.items():
                if csv_bytes(frame) != (bench.ROOT/f"{name}.csv").read_bytes():
                    raise ValueError(f"Different 143 table {name}")
        for name in TABLES:
            pieces[name].append(tables[name].assign(scenario=label))
        if TASK in panel:
            scores = tables["tasks"]
            pieces[TASK].append(scores.loc[scores.task == TASK].assign(scenario=label))
    return {name+".csv": csv_bytes(pd.concat(frames, ignore_index=True))
            for name, frames in pieces.items()}


def hashes():
    return {name: sha256((ROOT/name).read_bytes()).hexdigest() for name in FILES}


def verify(protocol, stamp, tasks):
    if hashes() != json.loads((ROOT/CHECKS).read_bytes()):
        raise ValueError("Invalid 153 checksums")
    with gzip.open(ROOT/LOG, "rt", encoding="utf8") as file:
        rows = list(map(json.loads, file))
    bench.audit(rows, protocol, stamp)
    for name, content in summaries(rows, tasks).items():
        if (ROOT/name).read_bytes() != content:
            raise ValueError(f"Different 153 table {name}")
    return rows


def write_once(name, content):
    with (ROOT/name).open("xb") as file:
        file.write(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for flag in ("freeze", "build", "check", "replay"):
        mode.add_argument("--"+flag, action="store_true")
    args = parser.parse_args()
    if args.freeze:
        if any((ROOT/p).exists() for p in (*FILES, CHECKS)):
            raise FileExistsError("Keep the registered 153 study")
        protocol, _, _ = registration(True)
        ROOT.mkdir(parents=True, exist_ok=True)
        write_once(PROTOCOL, serialize(protocol))
        print("Frozen 153, two corrected labels, 24 runs, 16 exclusions.")
        return
    protocol, stamp, data, tasks = locked(not args.check)
    if args.build:
        if any((ROOT/p).exists() for p in (LOG, *CSV, CHECKS)):
            raise FileExistsError("Use --check or --replay")
        rows = execute(protocol, stamp, data)
        tables = summaries(rows, tasks)
        if locked(True)[1] != stamp:
            raise ValueError("Protocol changed during build")
        write_once(LOG, gzip.compress(b"".join(map(bench.encode, rows)), mtime=0))
        for name, content in tables.items():
            write_once(name, content)
        write_once(CHECKS, bench.encode(hashes()))
    saved = verify(protocol, stamp, tasks)
    if args.replay:
        replay = execute(protocol, stamp, data)
        for new, old in zip(replay, saved, strict=True):
            bench.verify_replay(new, old)
        if locked(True)[1] != stamp or saved != verify(protocol, stamp, tasks):
            raise ValueError("Archive changed during replay")
        print(f"Exactly reproduced {len(saved)} corrected runs except CPU times.")
    print((ROOT/"decision.csv").read_text(encoding="utf8"))


if __name__ == "__main__":
    main()
