"""One worker per configuration. Only training and validation arrays enter this stage."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json

import numpy as np
from threadpoolctl import threadpool_limits

from research.capped246 import libraries as official
from research.capped246.data import digest
from research.carte258 import run as old
from research.relay259 import common as c, data
from research.relay259.common import encode, require, save

ARM = "libraries"
PLAN = c.location(ARM, "protocol.json")
TRIALS = c.location(ARM, "validation.jsonl")
LOCK = c.location(ARM, "decisions.json")
FILES = (*c.FILES, "research/relay259/libraries.py")
EXT = dict(catboost="cbm", lightgbm="txt", xgboost="ubj")


def design():
    meta = json.loads(c.SOURCES.read_bytes())["meta"]
    grid = {t: [{m: old.frozen.grid(m, d["n"][0]) for m in c.LIBS}
                for d in folds] for t, folds in meta.items()}
    return dict(meta=meta, grid=grid, modes=list(c.LIBS),
                files={p: c.hash_file(p) for p in FILES})


def prepare(task, j, m, info):
    x, y, _ = data.part(task, j, 0, info)
    v, z, _ = data.part(task, j, 1, info)
    schema = old.Schema(x, info)
    return schema, x, (schema.convert(x, m), y), (schema.convert(v, m), z)


def reload(m, path):
    if m == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier().load_model(str(path))
    if m == "lightgbm":
        from lightgbm import Booster
        return Booster(model_file=str(path))
    import xgboost as xgb
    b = xgb.Booster()
    b.load_model(path)
    b.set_param({"nthread": 1})
    return b


def load(m, path, valid, row):
    require(sha256(path.read_bytes()).hexdigest() == row["model"], "Inconsistent local cache")
    fitted = reload(m, path)
    raw = official.wrap(m, fitted).decision_function(valid[0])
    require(row["path"]["digest"] == digest(raw) and row["path"]["kept"] == official.count(m, fitted),
            "Serialized prefix mismatch")
    return fitted


def folder():
    return c.CACHE / c.hash_file(PLAN)


def path_for(root, key):
    t, j, m, i = key
    return root/f"{t}-{j}-{m}-{i}.{EXT[m]}"


def train(root, key, info, params):
    t, j, m, i = key
    dest = path_for(root, key)
    cached = dest.with_suffix(".json")
    if cached.exists():
        row = json.loads(cached.read_bytes())
        require(row["key"] == list(key) and row["model"] == sha256(dest.read_bytes()).hexdigest(),
                "Changed cache")
        return row
    schema, _, train_pair, valid = prepare(t, j, m, info)
    path, _, native, _, clock = old.fit(m, params, train_pair, valid, schema)
    native.save_model(str(dest))
    row = dict(key=list(key), path=path, ns=clock, model=sha256(dest.read_bytes()).hexdigest())
    load(m, dest, valid, row)
    tmp = cached.with_suffix(".partial")
    tmp.write_bytes(encode(row))
    tmp.replace(cached)
    return row


def warm():
    global limits
    limits = threadpool_limits(limits=1)


def run(workers):
    doc = design()
    save(PLAN, encode(doc))
    print("Library protocol", c.hash_file(PLAN), flush=True)
    root = folder()
    root.mkdir(exist_ok=True, parents=True)
    order = [(*key, i) for key in c.keys(doc) for i in range(6)]
    def cost(key):
        t, j, m, i = key
        d = doc["meta"][t][j]
        return d["n"][0]*(10+d["width"]+12*len(d["cats"]))*(20 if m == "catboost" else 1)
    records = {}
    with ProcessPoolExecutor(workers, initializer=warm) as pool:
        futures = {pool.submit(train, root, (t,j,m,i), doc["meta"][t][j], doc["grid"][t][j][m][i]):
                   (t,j,m,i) for t,j,m,i in sorted(order, key=cost, reverse=True)}
        for future in as_completed(futures):
            k = futures[future]
            try:
                records[k] = future.result()
            except Exception as exc:
                raise RuntimeError(f"Failed {k}") from exc
            print("trials", len(records), *k, flush=True)
    rows = {}
    for key in c.keys(doc):
        parts = [records[(*key, i)] for i in range(6)]
        rows[key] = dict(key=list(key), paths=[r["path"] for r in parts],
                         clocks=[[r["ns"] for r in parts]])
    require(c.plan(ARM) == doc, "Library plan changed")
    save(TRIALS, b"".join(encode(r) for r in rows.values()))
    save(LOCK, encode(c.decisions(ARM, doc, rows)))
    print("Locked", c.hash_file(LOCK))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=14)
    run(parser.parse_args().workers)
