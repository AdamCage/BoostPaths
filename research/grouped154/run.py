"""154. Matched grouped inner splits and explanations on the keyed subset of panel 143."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from research.clusters152 import run as prior
from research.confirm143 import bench, panel, stats
from research.joint115 import run as source
from research.holdout131.panel import _components
from boostpaths.clustered import ClusterTableBoost, cluster_split
import numpy as np
import pandas as pd


OUT = Path("results/154")
PROTOCOL = OUT/"protocol.json"
ARCHIVE = OUT/"runs.jsonl.gz"


@lru_cache(maxsize=1)
def registered():
    return bench.locked(False)


def design(t, o):
    cfg = registered()[0]
    mod = panel._registry()[t][1]
    frame, y, keys = mod._prepare(t)
    design = mod.load_design(t, o)
    idx = frame.index.get_indexer(design.tr_rows)
    if (idx < 0).any() or not np.array_equal(y[idx], design.y):
        raise ValueError("Source index mismatch")
    ids = _components(frame.iloc[idx], np.asarray(keys)[idx])
    x, y, test, yt, g = design.x, design.y, design.test, design.yt, design.groups
    old = cfg["splits"][t][str(o)]
    if (bench.digest(x, y, test, yt) != old["data_hash"] or bench.digest(g) != old["groups_hash"]
            or bench.digest(design.tr_rows, design.test_rows) != old["rows_hash"]
            or bench.match.profile(x, y, test, bench.match.design(t, x, test, g))["design_hash"] != old["design_hash"]):
        raise ValueError("Changed external design")
    splits = {j: cluster_split(y, ids, j) for s in bench.slots(o) for j in bench.seeds(s)}
    for a, b in splits.values():
        if np.intersect1d(ids[a], ids[b]).size:
            raise ValueError("Shared cluster")
    meta = dict(old, splits={str(j): bench.digest(*p) for j, p in splits.items()},
                counts={str(j): list(map(len, p)) for j, p in splits.items()})
    bench.validate_design(meta, t, o, cfg)
    return meta, (x, y, test, yt, g, splits), ids


def signature():
    files = ("research/grouped154/run.py", "research/grouped154/plan.md", "research/clusters152/run.py",
             "src/boostpaths/clustered.py", "src/boostpaths/streamed.py", "research/joint115/run.py",
             "results/152/runs.jsonl", "results/143/checksums.json", "results/143/tasks.csv")
    return dict(tasks=prior.tasks(), archive=registered()[1], model={"concentrated": "ClusterTableBoost"},
                params=ClusterTableBoost().get_params(), environment=bench.environment(),
                files={p: source.hash_file(p) for p in files})


def freeze():
    if PROTOCOL.exists() or ARCHIVE.exists():
        raise FileExistsError("Keep the registered protocol")
    cfg = signature()
    splits, units = {}, {}
    for task in cfg["tasks"]:
        splits[task], units[task] = {}, {}
        for o in bench.OUTERS:
            meta, _, ids = design(task, o)
            splits[task][str(o)] = meta
            units[task][str(o)] = bench.digest(ids)
    if signature() != cfg:
        raise ValueError("Changed signature")
    OUT.mkdir(exist_ok=True, parents=True)
    with PROTOCOL.open("xb") as f:
        f.write(bench.encode(dict(cfg, splits=splits, units=units)))
    print("Registered", len(bench.keys(cfg)), "runs")


def locked():
    raw = PROTOCOL.read_bytes()
    cfg = json.loads(raw)
    if {k: v for k, v in cfg.items() if k not in ("splits", "units")} != signature():
        raise ValueError("Changed protocol")
    return cfg, sha256(raw).hexdigest()


class Grouped(ClusterTableBoost):
    def fit(self, X, y, *, groups, validation_splits):
        for j, v in zip(self.seeds(), validation_splits, strict=True):
            if not np.array_equal(cluster_split(y, self._units, j)[1], v):
                raise ValueError("Unmatched grouping")
        return super().fit(X, y, units=self._units, groups=groups)


def execute(task, o, name, meta, unit_hash, stamp):
    fresh, data, ids = design(task, o)
    if fresh != meta or bench.digest(ids) != unit_hash:
        raise ValueError("Changed inputs")

    def get(seed):
        m = Grouped(random_state=seed)
        m._units = ids
        return m

    with patch.object(bench, "classifier", get):
        return [bench.measure((task, o, s, name), data, meta, stamp) for s in bench.slots(o)]


def collect(cfg, stamp, workers, saved):
    jobs = [(t, o, m) for t in cfg["tasks"] for o in bench.OUTERS for m in bench.METHODS]
    jobs.sort(key=lambda j: -cfg["splits"][j[0]][str(j[1])]["n_train"])
    keys = bench.keys(cfg)
    previous = dict(zip(keys, saved, strict=True)) if saved is not None else {}
    records = {}
    with ProcessPoolExecutor(workers, initializer=bench.warm) as pool:
        futures = {pool.submit(execute, t, o, m, cfg["splits"][t][str(o)],
                               cfg["units"][t][str(o)], stamp): (t, o, m) for t, o, m in jobs}
        for future in as_completed(futures):
            t, o, m = futures[future]
            for s, r in zip(bench.slots(o), future.result(), strict=True):
                key = t, o, s, m
                bench.check_row(r, key, cfg, stamp)
                if previous:
                    bench.verify_replay(r, previous[key])
                records[key] = r
            if len(records) % 20 == 0:
                print(len(records), "/", len(keys), flush=True)
    return [records[k] for k in keys]


def tables(rows, cfg, stamp):
    bench.audit(rows, cfg, stamp)
    ref = {(r["task"], r["model"]): r for r in map(json.loads, (prior.OUT/"runs.jsonl").read_bytes().splitlines())}
    for r in rows:
        names = {bench.OWN: "cluster", "catboost": "cat_whole"}
        if r["outer"] == r["seed"] == prior.SEED and r["model"] in names:
            old = ref[r["task"], names[r["model"]]]
            if r["raw_hash"] != old["raw_hash"] or r["logloss"] != old["logloss"]:
                raise ValueError("Changed first run from 152")
    frames = stats.tables(rows, cfg["tasks"])
    base = pd.read_csv(bench.ROOT/"tasks.csv").pivot(index="task", columns="model", values="logloss")
    new = frames["tasks"].pivot(index="task", columns="model", values="logloss")
    frames["grouping"] = pd.DataFrame([dict(model=m, **prior.paired(new[m], base.loc[new.index, m], .95))
                                       for m in bench.METHODS])
    for frame in frames.values():
        if "model" in frame:
            frame["model"] = frame["model"].replace({bench.OWN: "cluster"})
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("freeze", "build", "replay"):
        mode.add_argument("--"+flag, action="store_true")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.freeze:
        freeze()
        return
    cfg, stamp = locked()
    if args.build:
        if ARCHIVE.exists():
            raise FileExistsError("Use --replay")
        rows = collect(cfg, stamp, args.workers, None)
    else:
        rows = list(map(json.loads, gzip.decompress(ARCHIVE.read_bytes()).splitlines()))
    result = tables(rows, cfg, stamp)
    if args.replay:
        collect(cfg, stamp, args.workers, rows)
        print("Reproduced", len(rows), "runs except timings")
    if locked() != (cfg, stamp):
        raise ValueError("Protocol changed")
    if args.build:
        with ARCHIVE.open("xb") as f:
            f.write(gzip.compress(b"".join(map(bench.encode, rows)), mtime=0))
    for k, frame in result.items():
        target = OUT/(k+".csv")
        blob = frame.to_csv(index=False, lineterminator="\n").encode()
        if args.build:
            with target.open("xb") as f:
                f.write(blob)
        elif blob != target.read_bytes():
            raise ValueError("Archive table mismatch")
    print(result["decision"].to_string(index=False))


if __name__ == "__main__":
    main()
