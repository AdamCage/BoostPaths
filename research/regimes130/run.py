"""130. Compare archived explanations on panels 100 and 118, without model fitting."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

from research.audit119 import run as audit
from research.external101 import run as match
from research.holdout100 import bench as first
from research.holdout118 import bench as second
import numpy as np
import pandas as pd


ROOT = Path("results/130")
PRIOR = Path("results/129")
PANELS = {100: (first, match, 26, 26), 118: (second, audit, 24, 21)}
CONTROLS = ("compact_six", *match.LIBS)
MODELS = ("adaptive", *CONTROLS)
SHARED = ("n_train", "n_test", "features", "groups_hash", "data_hash")
TABLES = ("tasks", "summary", "effects", "coalitions")
FILES = ("protocol.json", *(n+".csv" for n in TABLES))
encode = match.encode


def seeds(panel):
    return tuple(panel*1000+i for i in range(11, 15))


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def signature():
    paths = [Path("research") / f for f in (
        "regimes130/run.py", "regimes130/plan.md", "external101/run.py", "audit119/run.py",
        "holdout100/bench.py", "holdout118/bench.py", "validation078/bench.py",
        "explain079/attribution.py", "compact087/run.py")]
    return dict(models=list(MODELS), prior=checksum(PRIOR / "protocol.json"),
                sources={p.as_posix(): second.previous._source_hash(p) for p in paths},
                inputs={str(i): checksum(Path(f"results/{i}/checksums.json")) for i in (100, 101, 118, 119)})


def recover(frame):
    """Undo 12-significant-digit CSV formatting on the known integer score grids."""
    for metric, denominator in (("fraction90", 2*frame.n*frame.groups),
                                ("top3", 3*frame.n), ("mask_win", 256*frame.n)):
        keep = frame.eligible if metric != "fraction90" else np.ones(len(frame), dtype=bool)
        values = frame.loc[keep, metric]
        units = denominator[keep]
        exact = np.rint(values*units)/units
        if (not values.between(0., 1.).all()
                or not np.allclose(exact, values, atol=1e-10, rtol=0.)):
            raise ValueError(f"Different counting rule for {metric}")
        frame.loc[keep, metric] = exact
    return frame


def history():
    registry, references, controls = {}, {}, []
    for panel, (base, old, total, eligible) in PANELS.items():
        for module in (base, old):
            if module.checksums() != json.loads((module.ROOT / "checksums.json").read_bytes()):
                raise ValueError("Changed source archive")
        config, token = base.locked(False)
        old_registry, _, prior = old.locked(False)[-3:]
        if (token != prior or set(old_registry) != set(config["tasks"]) or len(old_registry) != total
                or sum(m["eligible"] for m in old_registry.values()) != eligible):
            raise ValueError("Changed task coverage")
        with gzip.open(base.ROOT / "runs.jsonl.gz", "rt", encoding="utf-8") as file:
            rows = list(map(json.loads, file))
        base.audit(rows, config, token)
        for r in rows:
            if r["model"] == "compact_six":
                references[panel, r["task"], r["seed"]] = {k: r[k] for k in (*SHARED, "split_hash")}
        a, _, _, b = seeds(panel)
        for task, meta in old_registry.items():
            ref = references[panel, task, a]
            if (any(ref[k] != meta[k] for k in SHARED) or ref["split_hash"] != meta["splits"][str(a)]
                    or not second.previous._hash_ok(meta["splits"][str(b)])):
                raise ValueError("Changed explanation design")
            registry[panel, task] = meta
            references[panel, task, b] = dict(ref, split_hash=meta["splits"][str(b)])
        frame = pd.read_csv(old.ROOT / "tasks.csv")
        frame = frame[frame.model.isin(CONTROLS)].copy()
        if (len(frame) != total*4 or set(zip(frame.task, frame.model))
                != {(task, m) for task in old_registry for m in CONTROLS}):
            raise ValueError("Incomplete controls")
        for r in frame.itertuples():
            if any(getattr(r, k) != old_registry[r.task][k]
                   for k in ("eligible", "n", "groups", "features", "n_test")):
                raise ValueError("Incompatible attribution game")
        frame.insert(0, "panel", panel)
        controls.append(recover(frame))
    return registry, references, pd.concat(controls, ignore_index=True)


def paired_record(row, meta, reference):
    """Validate all splits. Only the first and fourth share an attribution design."""
    s = row["seed"]
    a, _, _, b = seeds(row["panel"])
    if (any(row[k] != value for k, value in reference.items())
            or not second.previous._hash_ok(row["raw_hash"])
            or not first._probabilities(row["weights"], 6)
            or len(row["rounds"]) != 6 or len(row["evaluated"]) != 6
            or not all(type(n) is int and type(t) is int and 1 <= n <= t <= 768
                       for n, t in zip(row["rounds"], row["evaluated"]))):
        raise ValueError("Unpaired inputs or invalid fit")
    e = row["explain"]
    if (e is not None) != (s in (a, b)):
        raise ValueError("Different explanation slots")
    if e is None:
        return None
    slots = dict(zip((a, b), match.SEEDS, strict=True))
    legacy = dict(row, seed=slots[s], model="tail")
    legacy_meta = dict(meta, splits={str(v): meta["splits"][str(k)] for k, v in slots.items()})
    match.validate(legacy, legacy_meta)
    names = ("scores_hash", "exact_hash", "mask_hash") if meta["eligible"] else ("scores_hash", "exact_hash")
    if not all(second.previous._hash_ok(e[k]) for k in names):
        raise ValueError("Invalid attribution hash")
    return legacy


def compare(frame):
    summaries, effects = [], []
    for key in (*PANELS, "pooled"):
        part = frame[frame.eligible].copy()
        if key != "pooled":
            part = part[part.panel == key].copy()
        # Use unique identifiers even if two panels contain equally named tasks.
        part["task"] = part.panel.astype(str)+"/"+part.task
        old = part.replace({"model": {"adaptive": "tail"}})
        bounds = match.bounds(old)
        bounds.insert(0, "panel", key)
        bounds.insert(1, "model", "adaptive")
        effects.append(bounds)
        remove = {"panel", "task", "model", "eligible", "groups", "features", "n", "n_test"}
        agg = {k: "max" if k.endswith("error") else "mean" for k in part if k not in remove}
        summary = part.groupby("model", as_index=False).agg(agg)
        summary.insert(0, "panel", key)
        summary.insert(2, "tasks", part.task.nunique())
        summaries.append(summary)
    return pd.concat(summaries, ignore_index=True), pd.concat(effects, ignore_index=True)


def tables(rows, registry, references, controls):
    expected = {(p, t, s) for p, t in registry for s in seeds(p)}
    if set(references) != expected:
        raise ValueError("Incomplete reference splits")
    index, trials = {}, []
    for row in rows:
        p, task, seed = key = row["panel"], row["task"], row["seed"]
        if key not in expected:
            raise ValueError("Unexpected or duplicate fit")
        expected.remove(key)
        meta = registry[p, task]
        actual = paired_record(row, meta, references[key])
        if actual is not None:
            index[key] = actual
            for unit in ("groups", "columns"):
                check = row["explain"]["oracle"][unit]
                trials.append(dict(panel=p, task=task, seed=seed, model="adaptive", eligible=meta["eligible"],
                                   unit=unit, checked="error" in check, changed=check["changed"],
                                   error=check.get("error", np.nan)))
    if expected:
        raise ValueError("Missing 129 records")
    per_task = []
    for p, task in sorted(registry):
        a, _, _, b = seeds(p)
        scores = match.pair(index[p, task, a], index[p, task, b])
        per_task.append(dict(scores, panel=p, model="adaptive"))
    frame = pd.concat([controls, pd.DataFrame(per_task)], ignore_index=True)
    frame = frame.sort_values(["panel", "task", "model"], ignore_index=True)
    summary, effects = compare(frame)
    checks = pd.DataFrame(trials).sort_values(["panel", "task", "seed", "unit"], ignore_index=True)
    return dict(tasks=frame, summary=summary, effects=effects, coalitions=checks)


def checksums():
    return {f: checksum(ROOT / f) for f in FILES} | {"runs129": checksum(PRIOR / "runs.jsonl")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("freeze", "build", "replay"):
        mode.add_argument("--"+flag, action="store_true")
    args = parser.parse_args()
    sign = signature()
    registry, references, controls = history()
    protocol = ROOT / "protocol.json"
    manifest = ROOT / "checksums.json"
    if args.freeze:
        if any((ROOT / f).exists() for f in (*FILES, "checksums.json")):
            raise FileExistsError("Keep the existing protocol")
        if sign != signature():
            raise ValueError("Changed sources")
        ROOT.mkdir(exist_ok=True, parents=True)
        with protocol.open("xb") as file:
            file.write(encode(sign))
        print(f"Registered {len(registry)} tasks, {sum(m['eligible'] for m in registry.values())} eligible.")
        return
    if protocol.read_bytes() != encode(sign):
        raise ValueError("Changed sources or control archives")
    if args.build:
        if manifest.exists():
            raise FileExistsError("Use --replay for a complete analysis")
    elif checksums() != json.loads(manifest.read_bytes()):
        raise ValueError("Changed results or 129 archive")
    blob = (PRIOR / "runs.jsonl").read_bytes()
    rows = list(map(json.loads, blob.splitlines()))
    result = tables(rows, registry, references, controls)
    if sign != signature() or sha256(blob).hexdigest() != checksum(PRIOR / "runs.jsonl"):
        raise ValueError("Changed inputs during analysis")
    for name, frame in result.items():
        path = ROOT / (name+".csv")
        data = frame.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        if args.build:
            path.write_bytes(data)
        elif path.read_bytes() != data:
            raise ValueError(f"Recalculation mismatch for {name}")
    if args.build:
        manifest.write_bytes(encode(checksums()))
    if args.replay:
        print(f"Recomputed all tables from {len(rows)} archived fits, without training.")
    print(result["summary"][["panel", "model", "tasks", *match.HARM]].round(6).to_string(index=False))
    print(result["effects"].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
