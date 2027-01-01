"""Native CatBoost on repeat 2. Replay uses serialized models, not another fit."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json

from research.energy255 import native as previous
from research.energy255.native import frame, keys, validate_fit
from research.gate252 import ledger as l
from research.gate252.ledger import encode, hash_file, require, save


OUT = l.ROOT / "results/256"
CACHE = l.ROOT / "outputs/offset256/native"
PLAN = OUT / "native_protocol.json"
TRIALS = OUT / "native_validation.jsonl"
LOCK = OUT / "native_decisions.json"
FITS = OUT / "native_evaluations.jsonl"
REPLAY = OUT / "native_replay.json"
FILES = (*previous.FILES, "research/offset256/data.py", "research/offset256/native.py")


def protocol():
    from research.offset256 import data
    from research.gate252 import search
    require(hash_file(data.META) == data.META_SHA, "Unexpected design snapshot")
    meta = json.loads(data.META.read_bytes())
    cats = {t: folds[0]["cats"] for t, folds in meta.items()}
    grid = {}
    for t, folds in meta.items():
        require(all(r["cats"] == cats[t] for r in folds), "Field type drift")
        extra = dict(cat_features=cats[t]) if cats[t] else {}
        grid[t] = [dict(catboost=[dict(p, **extra) for p in search.parameters("catboost", v["n"][0])])
                   for v in folds]
    return dict(cap=l.CAP, meta=meta, cats=cats, grid=grid, files={f: hash_file(f) for f in FILES})


def _job(key, info, params, phase, folder, expected):
    """Run one frozen configuration, keeping native model bytes outside Git."""
    from research.offset256 import data
    from research.gate252 import search
    from catboost import CatBoostClassifier
    t, j, m, i = key
    model_file = folder / f"{t}-{j}-{i}.cbm"

    def role(z):
        x, y = data.part(t, j, z, info)
        return frame(x, info["groups_x"], info["cats"]), y

    if phase == "replay":
        from research.capped246.data import digest
        native = CatBoostClassifier().load_model(str(model_file))
        valid = native.predict(role(1)[0], prediction_type="RawFormulaVal", thread_count=1)
        require(native.tree_count_ == expected["kept"] and digest(valid) == expected["digest"],
                "Serialized prefix changed")
    else:
        require(phase in ("select", "score"), "Unexpected native phase")
        path, _, native, _, ns = search.path(m, params, role(0), role(1), l.CAP)
        if phase == "select":
            return dict(key=list(key), path=path, ns=ns)
        require(encode(path) == encode(expected), "Refit changed validation trajectory")
        tmp = model_file.with_suffix(".partial")
        native.save_model(str(tmp), format="cbm")
        tmp.replace(model_file)
    return native.predict(role(2)[0], prediction_type="RawFormulaVal", thread_count=1)


def _limit(workers):
    # A local limit changes only concurrency, never the parameter or model order.
    path = CACHE / "workers.txt"
    return min(workers, max(1, int(path.read_text()))) if path.exists() else workers


def execute(doc, workers, phase, trials=None):
    """Prioritize expensive categorical tasks and restore canonical order on output."""
    require(workers > 0 and (phase == "select") == (trials is None), "Invalid phase")
    token = hash_file(PLAN if trials is None else LOCK)
    folder = CACHE / token
    folder.mkdir(parents=True, exist_ok=True)
    results = {}
    jobs = [(*k, i) for k in keys(doc) for i in range(6)]
    jobs.sort(key=lambda k: (k[0] != "coupon", k[0] != "amazon", -doc["meta"][k[0]][k[1]]["n"][0]))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {}
        while jobs or pending:
            limit = _limit(workers)
            while jobs and len(pending) < limit:
                k = jobs.pop(0)
                t, j, m, i = k
                path = folder / f"{t}-{j}-{i}.json"
                if trials is None and path.exists():
                    results[k] = json.loads(path.read_bytes())
                    continue
                expected = None if trials is None else trials[k[:3]]["paths"][i]
                future = pool.submit(_job, k, doc["meta"][t][j], doc["grid"][t][j][m][i],
                                     phase, folder, expected)
                pending[future] = k, path
            if not pending:
                break
            for future in wait(pending, return_when=FIRST_COMPLETED).done:
                k, path = pending.pop(future)
                results[k] = future.result()
                if trials is None:
                    tmp = path.with_suffix(".partial")
                    tmp.write_bytes(encode(results[k]))
                    tmp.replace(path)
                print(phase, len(results), *k, flush=True)
    require(token == hash_file(PLAN if trials is None else LOCK), "Native lock changed")
    return b"".join(encode(_combine(k, [results[(*k, i)] for i in range(6)], doc, trials))
                    for k in keys(doc))


def _combine(k, parts, doc, trials):
    if trials is None:
        require([v["key"] for v in parts] == [[*k, i] for i in range(6)], "Cache key")
        paths = [v["path"] for v in parts]
        best = min(range(6), key=lambda i: paths[i]["best"])
        row = dict(key=list(k), paths=paths, best=best, digest=l.signature(paths),
                   clock=[dict(train=[v["ns"] for v in parts])])
        l.validate(row, doc)
        return row
    import numpy as np
    from research.guarded247.audit import score
    from research.offset256 import data
    t, j, _ = k
    trial = trials[k]
    _, y = data.part(t, j, 2, doc["meta"][t][j])
    scores = [score(y, f) for f in parts]
    results = dict(first=scores[0], best=scores[trial["best"]], mean=score(y, np.mean(parts, axis=0)))
    row = dict(key=list(k), valid=trial["digest"], scores=scores, results=results)
    validate_fit(row, trial)
    return row


def decisions(doc, trials):
    require(list(trials) == keys(doc), "Native coverage")
    for row in trials.values():
        l.validate(row, doc)
    return dict(plan=hash_file(PLAN), trials=hash_file(TRIALS),
                winners=[v["best"] for v in trials.values()], rules=["first", "best", "mean"])


def _locked(doc):
    require(PLAN.read_bytes() == encode(doc), "Native plan drift")
    trials = l.read(TRIALS)
    require(LOCK.read_bytes() == encode(decisions(doc, trials)), "Invalid native decisions")
    return trials


def _receipt():
    doc = json.loads(PLAN.read_bytes())
    require(doc["files"] == {p: hash_file(p) for p in FILES} and doc["cap"] == l.CAP
            and len(doc["meta"]) == 18, "Native protocol")
    trials, fits = _locked(doc), l.read(FITS)
    require(list(fits) == keys(doc), "Incomplete scores")
    for k, row in fits.items():
        validate_fit(row, trials[k])
    return dict(lock=hash_file(LOCK), evaluations=hash_file(FITS), paths=6*len(fits),
                replay="reload cbm, verify validation logits, repeat test prediction")


def verify():
    receipt = _receipt()
    require(REPLAY.read_bytes() == encode(receipt), "Native replay changed")
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("plan", "select", "score", "replay", "verify"))
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    if args.phase == "verify":
        print(verify())
        return
    doc = protocol()
    if args.phase in ("plan", "select"):
        OUT.mkdir(exist_ok=True, parents=True)
        save(PLAN, encode(doc))
        print("Native protocol", hash_file(PLAN), "code", doc["files"]["research/offset256/native.py"],
              flush=True)
        if args.phase == "select":
            save(TRIALS, execute(doc, args.workers, args.phase))
            require(PLAN.read_bytes() == encode(protocol()), "Native plan drift")
            save(LOCK, encode(decisions(doc, l.read(TRIALS))))
            print("Locked", hash_file(LOCK))
        return
    trials = _locked(doc)
    if args.phase == "score":
        save(FITS, execute(doc, args.workers, args.phase, trials))
        print(_receipt())
    else:
        receipt = _receipt()
        require(execute(doc, args.workers, args.phase, trials) == FITS.read_bytes(), "Native replay mismatch")
        save(REPLAY, encode(receipt))
        print(verify())


if __name__ == "__main__":
    main()
