"""109. Paired LocalPairBoost explanations with the frozen 101 controls."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
from hashlib import sha256
import json
from pathlib import Path
import time

from research.external101 import run as match
from research.local106 import run as prior
from boostpaths.local_pair import LocalPairBoost, pairs
import numpy as np
import pandas as pd


ROOT = Path("results/109")
ARCHIVE = ROOT / "runs.jsonl.gz"
PROTOCOL = ROOT / "protocol.json"
MANIFEST = ROOT / "checksums.json"
TABLES = (*match.TABLES, "changes")
SEEDS = match.SEEDS
BASE, LOCAL = "compact_six", "local"
encode, digest = match.encode, prior.digest


def sources(training):
    registry, _, stamp = match.locked(training)
    if match.checksums() != json.loads((match.ROOT / "checksums.json").read_bytes()):
        raise ValueError("Changed 101 archive")
    if prior.setup(training) != json.loads(prior.PROTOCOL.read_bytes()):
        raise ValueError("Changed 106 setup")
    with gzip.open(match.ARCHIVE, "rt", encoding="utf-8") as file:
        rows = match.first_rows(stamp) + list(map(json.loads, file))
    control = match.tables(rows, registry)
    bases = {(r["task"], r["seed"]): r for r in rows if r["model"] == BASE}
    old = list(map(json.loads, prior.ARCHIVE.read_bytes().splitlines()))
    prior.tables(old)
    first = {r["task"]: r for r in old if r["seed"] == SEEDS[0] and r["series"] == 100}
    if (set(registry) != set(first) or len(registry) != 26
            or not all(v["eligible"] for v in registry.values())):
        raise ValueError("Expected the complete 26-task 101 panel")
    files = [Path(__file__), Path(__file__).with_name("plan.md"), Path("src/boostpaths/group_tail.py"),
             prior.PROTOCOL, prior.ARCHIVE, match.ROOT / "checksums.json"]
    hashes = {p.name: prior.bench.previous._source_hash(p) for p in files}
    return hashes, registry, bases, first, control


def fingerprint(selection):
    return sha256(encode(selection)).hexdigest()


def inspect(task, meta):
    """Reconstruct both candidate lists from construction X alone."""
    data, inputs = match.prepared(task, meta["categorical"])
    if data != meta:
        raise ValueError(f"{task}: mismatched 101 input, split or explanation design")
    x, _, _, _, splits = inputs
    design = {}
    for seed, (train, _) in splits.items():
        if len(train) > 16384:
            raise ValueError("The reference must be CompactBoostSix for this panel")
        options = pairs(x[train])
        design[str(seed)] = dict(n_inner=len(train), pairs=len(options),
                                 candidates_hash=fingerprint(options))
    return design, inputs


def schedule(registry, first):
    plan = {}
    for task, meta in registry.items():
        design, _ = inspect(task, meta)
        old, selected = first[task], design[str(SEEDS[0])]
        if (old["base"] != BASE or old["pairs"] != selected["pairs"]
                or old["n_inner"] != selected["n_inner"]):
            raise ValueError(f"{task}: different 106 construction or candidates")
        plan[task] = design
    return plan


def refit(design):
    return any(s["pairs"] for s in design.values())


def explain(task, seed, base, inputs, settings):
    """Return no model, neighbour coordinates, residuals or per-row predictions."""
    raw_hash = base_hash = base["raw_hash"]
    e = base["explain"]
    choice, active, groups_used = None, False, []
    if inputs is not None:
        x, y, test, groups, splits = inputs
        _, val = splits[seed]
        start = time.perf_counter()
        model = LocalPairBoost(random_state=seed).fit(x, y, validation_indices=val)
        inner = model.base_
        base_hash = digest(inner.decision_function(test))
        if (base_hash != base["raw_hash"] or inner.rounds_.tolist() != base["rounds"]
                or inner.weights_.tolist() != base["weights"]
                or list(map(len, inner.validation_curves_)) != base["evaluated"]
                or digest(*inner.validation_curves_) != base["curves_hash"]
                or model.n_pairs_ != settings["pairs"]):
            raise ValueError(f"{task}/{seed}: base predictions or selection changed")
        choice, active = model.choice_, model.index_ is not None
        if active:
            groups_used = [int(groups[j]) for j in choice["pair"]]
        raw_hash = digest(model.decision_function(test))
        acquired = time.perf_counter()
        # 101 dispatches exact explanations by name. Here that branch runs on
        # the full local estimator, including the 256-neighbour masking queries.
        e = match.collect(task, seed, BASE, model, x, y, test, groups)
        elapsed = time.perf_counter()-acquired
        print(f"{task}/{seed} active={active} fit+check={acquired-start:.2f}s "
              f"explanations={elapsed:.2f}s", flush=True)
    return dict(task=task, seed=seed, model=LOCAL, refit=inputs is not None,
                active=active, pairs=settings["pairs"], group_pair=groups_used,
                choice_hash=fingerprint(choice), raw_hash=raw_hash, base_hash=base_hash,
                explain=dict(e, method=LOCAL))


def fit_task(task, meta, design, base_rows):
    check, inputs = inspect(task, meta)
    if check != design:
        raise ValueError(f"{task}: selection changed")
    return [explain(task, seed, base_rows[seed], inputs, design[str(seed)]) for seed in SEEDS]


def run(registry, plan, bases, workers):
    actual = []
    with ProcessPoolExecutor(workers) as pool:
        work = []
        for task, design in plan.items():
            saved = {s: bases[task, s] for s in SEEDS}
            if refit(design):
                work.append(pool.submit(fit_task, task, registry[task], design, saved))
            else:
                actual.extend(explain(task, s, saved[s], None, design[str(s)]) for s in SEEDS)
        for job in as_completed(work):
            actual.extend(job.result())
    return sorted(actual, key=lambda row: (row["task"], row["seed"]))


def checked(row, base, meta, design, old):
    """Validate the local record. Adapt names only for the existing 101 scorer."""
    seed = row["seed"]
    e = row["explain"]
    if (row["model"] != LOCAL or e["method"] != LOCAL or row["task"] != base["task"]
            or seed != base["seed"] or row["base_hash"] != base["raw_hash"]
            or row["refit"] != refit(design) or row["pairs"] != design[str(seed)]["pairs"]
            or any(not prior.bench.previous._hash_ok(row[k]) for k in ("raw_hash", "choice_hash"))
            or not isinstance(row["active"], bool)
            or (row["pairs"] == 0) != (row["choice_hash"] == fingerprint(None))):
        raise ValueError("Inconsistent local metadata")
    if seed == SEEDS[0]:
        if (old["task"] != row["task"] or old["base_hash"] != row["base_hash"]
                or old["raw_hash"] != row["raw_hash"] or old["active"] != row["active"]
                or old["pairs"] != row["pairs"] or fingerprint(old["selected"]) != row["choice_hash"]):
            raise ValueError("Disagreement with 106")
    if row["active"]:
        if (not row["pairs"] or len(row["group_pair"]) != 2 or
                any(type(j) is not int or not 0 <= j < meta["groups"] for j in row["group_pair"])):
            raise ValueError("Invalid selected pair")
    elif (row["group_pair"] or row["raw_hash"] != base["raw_hash"]
          or e != dict(base["explain"], method=LOCAL)):
        raise ValueError("Inactive correction must match 101 exactly")
    adapted = dict(base, raw_hash=row["raw_hash"], explain=dict(e, method=BASE))
    match.validate(adapted, meta)
    return adapted


def tables(rows, registry, plan, bases, first, control):
    if [(r["task"], r["seed"]) for r in rows] != [(t, s) for t in sorted(registry) for s in SEEDS]:
        raise ValueError("Incomplete, duplicate or reordered local fits")
    index = {(r["task"], r["seed"]): r for r in rows}
    pairs_out, oracles, changes = [], [], []
    for task in sorted(registry):
        paired = []
        for seed in SEEDS:
            r = index[task, seed]
            verified = checked(r, bases[task, seed], registry[task], plan[task], first[task])
            paired.append(verified)
            for unit, c in sorted(r["explain"]["oracle"].items()):
                oracles.append(dict(task=task, seed=seed, model=LOCAL, eligible=True, unit=unit,
                                    checked="error" in c, **c))
        result = dict(match.pair(*paired), model=LOCAL)
        pairs_out.append(result)
        base = match.pair(*(bases[task, s] for s in SEEDS))
        state = {f"active_{s}": index[task, s]["active"] for s in SEEDS}
        deltas = {key: result[key]-base[key] for key in (*match.HARM, "exact_fraction90",
                                                        "exact_top3", "exact_mask_win")}
        changes.append(dict(task=task, refit=refit(plan[task]), active=sum(state.values()),
                            **state, **deltas))
    local = pd.DataFrame(pairs_out)
    tasks = pd.concat([control["tasks"], local], ignore_index=True)
    # 101 contrasts its primary estimator against CompactBoostSix and the
    # three libraries. Substitute the current primary model in this slot.
    main = tasks[tasks.model != "tail"].replace({"model": {LOCAL: "tail"}})
    effects = match.bounds(main)
    effects.insert(0, "model", LOCAL)
    columns = {key: "max" if key.endswith("error") else "mean"
               for key in control["summary"] if key != "model"}
    summary = tasks.groupby("model", as_index=False).agg(columns)
    coalitions = pd.concat([control["coalitions"], pd.DataFrame(oracles)], ignore_index=True)
    return dict(tasks=tasks, summary=summary, effects=effects, coalitions=coalitions,
                changes=pd.DataFrame(changes))


def checksums():
    return {f.name: sha256(f.read_bytes()).hexdigest()
            for f in (PROTOCOL, ARCHIVE, *(ROOT / (name+".csv") for name in TABLES))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("freeze", "build", "replay"):
        mode.add_argument("--"+flag, action="store_true")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 17))
    args = parser.parse_args()
    training = args.build or args.replay or args.freeze
    hashes, registry, bases, first, control = sources(training)
    if args.freeze:
        if PROTOCOL.exists() or ARCHIVE.exists() or MANIFEST.exists():
            raise FileExistsError("Keep the existing protocol and archive")
        plan = schedule(registry, first)
        ROOT.mkdir(exist_ok=True, parents=True)
        with PROTOCOL.open("xb") as file:
            file.write(encode(dict(hashes=hashes, plan=plan, seeds=SEEDS)))
        print("Refit for both seeds:", sorted(t for t, d in plan.items() if refit(d)))
        return
    frozen = json.loads(PROTOCOL.read_bytes())
    plan = frozen["plan"]
    if (hashes != frozen["hashes"] or list(SEEDS) != frozen["seeds"] or set(plan) != set(registry)
            or (training and schedule(registry, first) != plan)):
        raise ValueError("Changed sources or selection plan")
    if args.build:
        if ARCHIVE.exists() or MANIFEST.exists():
            raise FileExistsError("Use --replay to verify a completed archive")
    else:
        if json.loads(MANIFEST.read_bytes()) != checksums():
            raise ValueError("Changed 109 results")
        with gzip.open(ARCHIVE, "rt", encoding="utf-8") as file:
            rows = list(map(json.loads, file))
    if training:
        actual = run(registry, plan, bases, args.workers)
        if sources(True)[0] != hashes or json.loads(PROTOCOL.read_bytes()) != frozen:
            raise ValueError("Changed sources during computation")
        if args.replay and rows != actual:
            raise ValueError("Different refits or archived measurements")
        rows = actual
    result = tables(rows, registry, plan, bases, first, control)
    if args.build:
        ARCHIVE.write_bytes(gzip.compress(b"".join(map(encode, rows)), mtime=0))
    for name in TABLES:
        path = ROOT / (name+".csv")
        blob = result[name].to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        if args.build:
            path.write_bytes(blob)
        elif path.read_bytes() != blob:
            raise ValueError(f"Different table {name}")
    if args.build:
        MANIFEST.write_bytes(encode(checksums()))
    for name in ("summary", "effects"):
        print(result[name].round(6).to_string(index=False))
    print(result["changes"].query("refit").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
