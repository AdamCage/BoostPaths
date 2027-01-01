"""Native CatBoost on official repeat 3 with the study 256 scheduler and validators."""
import argparse
from importlib.util import find_spec, module_from_spec
import json

from research.energy255.native import frame, keys, validate_fit
from research.gate252 import ledger as l
from research.gate252.ledger import encode, hash_file, require, save
from research.offset256 import native as previous


OUT = l.ROOT / "results/257"
CACHE = l.ROOT / "outputs/loom257/native"
PLAN = OUT / "native_protocol.json"
TRIALS = OUT / "native_validation.jsonl"
LOCK = OUT / "native_decisions.json"
FITS = OUT / "native_evaluations.jsonl"
REPLAY = OUT / "native_replay.json"
FILES = (*previous.FILES, "research/loom257/data.py", "research/loom257/native.py")


def protocol():
    from research.loom257 import data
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
    from research.loom257 import data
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


def _combine(k, parts, doc, trials):
    if trials is None:
        return previous._combine(k, parts, doc, trials)
    import numpy as np
    from research.guarded247.audit import score
    from research.loom257 import data
    t, j, _ = k
    trial = trials[k]
    _, y = data.part(t, j, 2, doc["meta"][t][j])
    scores = [score(y, f) for f in parts]
    results = dict(first=scores[0], best=scores[trial["best"]], mean=score(y, np.mean(parts, axis=0)))
    row = dict(key=list(k), valid=trial["digest"], scores=scores, results=results)
    validate_fit(row, trial)
    return row


def _scheduler():
    # The published scheduler uses module-level constants. Keep all 256 state
    # untouched, binding only paths and the two callbacks that read role arrays.
    spec = find_spec("research.offset256.native")
    engine = module_from_spec(spec)
    spec.loader.exec_module(engine)
    engine.CACHE, engine.OUT = CACHE, OUT
    engine.PLAN, engine.TRIALS, engine.LOCK = PLAN, TRIALS, LOCK
    engine.FITS, engine.REPLAY, engine.FILES = FITS, REPLAY, FILES
    engine._job, engine._combine = _job, _combine
    return engine


_engine = _scheduler()
execute = _engine.execute
decisions = _engine.decisions
verify = _engine.verify
_locked = _engine._locked
_receipt = _engine._receipt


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
        print("Native protocol", hash_file(PLAN), "code", doc["files"]["research/loom257/native.py"],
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
