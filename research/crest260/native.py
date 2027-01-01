"""Train two independent copies using whole validation groups and complementary roles."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json

import numpy as np

from boostpaths.crest_paths.model import clusters
from research.capped246.data import digest
from research.relay259 import data, libraries as lib
from research.relay259.common import plan as parent
from research.crest260 import ledger as l
from research.crest260.ledger import require, encode, save


def design():
    old, crest = parent("libraries"), parent("sieve")
    files = sorted({*old["files"], *crest["files"], "research/relay259/tables.py",
            "results/259/libraries_protocol.json", "results/259/sieve_protocol.json",
            "results/259/libraries_evaluations.jsonl", "results/259/sieve_evaluations.jsonl",
            *(f"src/boostpaths/crest_paths/{f}.py" for f in
              ("__init__", "model", "credits", "basis", "calibrate")),
            *(f"research/crest260/{f}" for f in ("plan.md", "ledger.py", "native.py"))})
    grid = old["grid"]
    for task, folds in grid.items():
        for j, methods in enumerate(folds):
            for m, configs in methods.items():
                for i, config in enumerate(configs):
                    config["random_seed" if m == "catboost" else "seed"] = l.SEED+i
            methods["crest"] = crest["grid"][task][j]["solo"]
    return dict(grid=grid, meta=old["meta"], files={s: l.hash_file(s) for s in files})


def halves(v, entities):
    g = clusters(v, entities)
    count = int(g.max())+1
    require(count >= 2, "Validation groups")
    return g, np.random.default_rng([l.SEED, 260, 0]).permutation(count)[g] % 2


def train(root, key, info, params):
    task, j, m, side, i = key
    dest = lib.path_for(root/str(side), (task, j, m, i))
    cached = dest.with_suffix(".json")
    if cached.exists():
        row = json.loads(cached.read_bytes())
        require(row["key"] == list(key) and row["model"] == sha256(dest.read_bytes()).hexdigest(),
                "Changed cache")
        return row
    x, y, _ = data.part(task, j, 0, info)
    v, z, group = data.part(task, j, 1, info)
    g, assign = halves(v, group)
    take = assign == side
    schema = lib.old.Schema(x, info)
    base, split = (schema.convert(x, m), y), (schema.convert(v[take], m), z[take])
    path, _, native, _, clock = lib.old.fit(m, params, base, split, schema)
    native.save_model(str(dest))
    row = dict(key=list(key), path=path, ns=clock, model=sha256(dest.read_bytes()).hexdigest(),
               fold=digest(g, assign), n=int(take.sum()))
    lib.load(m, dest, split, row)
    tmp = cached.with_suffix(".partial")
    tmp.write_bytes(encode(row))
    tmp.replace(cached)
    return row


def directory(run):
    return l.CACHE/l.hash_file(l.PLAN)/run


def run(workers, copies):
    doc = design()
    l.OUT.mkdir(parents=True, exist_ok=True)
    save(l.PLAN, encode(doc))
    print("Frozen", l.hash_file(l.PLAN), flush=True)
    order = [(*key, side, i) for key in l.keys(doc, "native") for side in range(2) for i in range(6)]
    for replica in copies:
        for i in range(2):
            (directory(replica)/str(i)).mkdir(exist_ok=True, parents=True)

    def cost(key):
        t, j, m, _, _ = key
        d = doc["meta"][t][j]
        return d["n"][0]*(10+d["width"]+12*len(d["cats"]))*(20 if m == "catboost" else 1)

    done = {}
    with ProcessPoolExecutor(workers, initializer=lib.warm) as pool:
        futures = {}
        for key in sorted(order, key=cost, reverse=True):
            t, j, m, side, i = key
            for replica in copies:
                f = pool.submit(train, directory(replica), key, doc["meta"][t][j], doc["grid"][t][j][m][i])
                futures[f] = key, replica
        for f in as_completed(futures):
            key, replica = futures[f]
            try:
                row = f.result()
            except Exception as exc:
                raise RuntimeError(f"Failed {key} {replica}") from exc
            done[key, replica] = row
            if len(done) % 10 == 0 or len(done) == len(futures):
                print("fits", len(done), *key, replica, flush=True)
            if all((key, copy) in done for copy in copies):
                for copy in copies:
                    require(done[key, copy]["path"] == row["path"], "Unstable trajectory")
    require(doc == l.plan(), "Protocol changed")
    if len(copies) == 2:
        print("Reproduced", len(order), "trajectories", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--replay-only", action="store_true")
    args = parser.parse_args()
    run(args.workers, ("replay",) if args.replay_only else ("fit", "replay"))
