"""External measurements after both arms are locked. Never select on a test score."""
import argparse
from hashlib import sha256
import json

import numpy as np

from research.capped246 import libraries as official
from research.capped246.data import digest
from research.guarded247.audit import score
from research.relay259 import common as c, data, games, libraries, search, refit
from research.relay259.common import encode, require, save


def structure(model):
    encoder = model.encoder_
    trace = model.levels_[model.levels_[:, :, 0] > 0]
    pairs = [list(map(int, key)) for key in encoder.pairs_]
    return dict(pairs=pairs, levels=len(trace), nodes=int(trace[:, 0].sum()),
                digest=digest(model.rules_, model.values_, model.energy_, model.levels_),
                gates=getattr(encoder, "checks_", []))


def loaded(key, info, valid, paths, root):
    models = []
    m = key[2]
    for i, path in enumerate(paths):
        file = libraries.path_for(root, (*key, i))
        row = json.loads(file.with_suffix(".json").read_bytes())
        require(row["key"] == [*key, i] and encode(row["path"]) == encode(path), "Library trial mismatch")
        models.append(official.wrap(m, libraries.load(m, file, valid, row)))
    return models


def evaluate(key, grid, info, paths, choices, stage, root):
    task, j, m = key
    exact = None
    traces = []
    if m in c.LIBS:
        schema, x, _, valid = libraries.prepare(task, j, m, info)
        models = loaded(key, info, valid, paths, root if stage == "score" else root/"refit")

        def predict(a):
            frame = schema.convert(a, m)
            return np.column_stack([model.decision_function(frame) for model in models])
    else:
        x, y, g = data.part(task, j, 0, info)
        v, z, _ = data.part(task, j, 1, info)
        models = []
        for params, old in zip(grid, paths, strict=True):
            new, _, model = search.fit(m, params, (x, y), (v, z), g, info)
            require(encode(new) == encode(old), "Changed validation history")
            models.append(model)
            traces.append(structure(model))

        def predict(a):
            return np.column_stack([model.decision_function(a) for model in models])

        def exact(a, r):
            b, phi = zip(*(model.explain(a, reference=r) for model in models), strict=True)
            return float(np.mean(b)), np.mean(phi, axis=0)

    test, response, _ = data.part(task, j, 2, info)
    raw = predict(test)
    require(raw.shape == (len(test), 6) and np.isfinite(raw).all(), "External logits")
    stats = {rule: score(response, raw[:, ids].mean(-1)) for rule, ids in choices.items()}
    game = games.audit(task, x, test, lambda a: predict(a).mean(-1), exact)
    return dict(key=list(key), results=stats, raw=digest(raw),
                scores=[score(response, r) for r in raw.T], display=game, structure=traces)


def protocol():
    result = {}
    for arm, module in (("sieve", search), ("libraries", libraries)):
        doc, _, lock = c.locked(arm)
        require(encode(doc) == encode(module.design()), "Grid drift")
        result[arm] = sha256(encode(lock)).hexdigest()
    result["files"] = {p: c.hash_file("research/relay259/"+p+".py") for p in
                       ("evaluate", "games", "refit", "tables")}
    return result


def run(stage, arm, workers):
    plan = protocol()
    path = c.OUT/"evaluation_protocol.json"
    save(path, encode(plan))
    if arm == "libraries" and stage == "replay":
        require(refit.OUT.read_bytes() == encode(refit.receipt()), "Missing second library fit")
    doc, trials, lock = c.locked(arm)
    cache = c.CACHE / c.hash_file(path) / (arm+"_"+stage)
    root = libraries.folder()

    def arguments(key):
        t, j, m = key
        return trials[key]["paths"], lock["choices"][t][j][m], stage, root

    def cost(key):
        t, j, m = key
        p = doc["meta"][t][j]["width"]
        time = sum(trials[key]["clocks"][0])*1.e-9 if arm == "sieve" else 0.
        return time + (2**p if p <= 10 else 8*p)*sum(path["kept"] for path in trials[key]["paths"])*1.e-5

    result = search.batch(doc, workers, cache, evaluate, arguments, cost)
    require(plan == protocol(), "Changed protocol")
    payload = b"".join(encode(r) for r in result.values())
    dest = c.location(arm, "evaluations.jsonl")
    if stage == "score":
        save(dest, payload)
    else:
        require(payload == dest.read_bytes().replace(b"\r\n", b"\n"), "Changed evaluation")
        save(c.location(arm, "replay.json"), encode(dict(evaluations=c.hash_file(dest),
             jobs=len(result), plan=c.hash_file(path), lock=plan[arm])))
    print(arm, stage, len(result), c.hash_file(dest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("score", "replay"))
    parser.add_argument("arm", choices=("sieve", "libraries"))
    parser.add_argument("--workers", type=int, default=14)
    options = parser.parse_args()
    run(options.stage, options.arm, options.workers)
