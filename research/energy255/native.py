"""CatBoost sensitivity on unchanged 255 roles, with native categorical handling."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json

from research.gate252 import ledger as l
from research.gate252.ledger import encode, hash_file, require, save


OUT = l.ROOT / "results/255"
CACHE = l.ROOT / "outputs/energy255/native"
PLAN = OUT / "native_protocol.json"
TRIALS = OUT / "native_validation.jsonl"
LOCK = OUT / "native_decisions.json"
FITS = OUT / "native_evaluations.jsonl"
REPLAY = OUT / "native_replay.json"
FILES = (
    "env/regularization/uv.lock",
    *(f"research/{f}.py" for f in (
        "energy255/native", "energy255/data", "gate252/arena", "gate252/ledger", "gate252/search",
        "shared249/search", "pooled248/search", "guarded247/search", "guarded247/audit",
        "capped246/ledger", "capped246/data", "capped246/libraries", "canopy243/race",
        "cpu202/search", "hybrid071/baselines")),
)


def categorical(s):
    """Mirror arena._source's type rules using just the authenticated header."""
    from research.gate252 import arena
    header = arena._read(*arena._files(s)[0]).split(b"@DATA", 1)[0].decode("utf-8")
    attrs = [a.split(None, 2)[1:] for a in header.splitlines() if a.upper().startswith("@ATTRIBUTE ")]
    fields = [(name.strip("'\""), kind) for name, kind in attrs if name.strip("'\"") != s.target]
    require(len(fields) == s.fields, "ARFF feature count")
    return [i for i, (name, kind) in enumerate(fields)
            if name not in ("Dt_Customer", "experience") and kind not in ("REAL", "INTEGER")]


def frame(x, groups, cats):
    """Invert the training dictionary without changing any input information.

    The 3–9 level blocks become 1-based codes, with all-zero (unseen) mapped
    to 0. Keep scalar ranks for larger vocabularies, including 0 for unseen.
    Keep the original binary fallback and the fitted category for a literal '?'.
    """
    import numpy as np
    import pandas as pd
    n = len(set(groups))
    require(len(groups) == x.shape[1] and set(groups) == set(range(n))
            and set(cats) <= set(groups), "Column map")
    if not cats:
        require(groups == list(range(n)), "Unexpected numerical expansion")
        return x
    out = {}
    for i in range(n):
        a = x[:, np.asarray(groups) == i]
        if i not in cats:
            require(a.shape[1] == 1, "Multiple numerical columns")
            value = a[:, 0]
        elif a.shape[1] == 1:
            value = a[:, 0].astype(np.int64)
            require(np.array_equal(value, a[:, 0]) and value.min() >= 0, "Invalid category rank")
        else:
            require(3 <= a.shape[1] <= 9 and np.isin(a, [0, 1]).all()
                    and (a.sum(1) <= 1).all(), "Invalid categorical block")
            value = np.where(a.any(1), a.argmax(1) + 1, 0)
        out[str(i)] = value
    return pd.DataFrame(out)


def protocol():
    from research.energy255 import data
    from research.gate252 import arena, search
    meta = json.loads(data.META.read_bytes())
    require(tuple(meta) == data.TASKS and len(meta) == 18, "Design coverage")
    cats = {t: categorical(arena.SOURCES[t]) for t in meta}
    grid = {}
    for t, folds in meta.items():
        extra = dict(cat_features=cats[t]) if cats[t] else {}
        grid[t] = [dict(catboost=[dict(p, **extra) for p in search.parameters("catboost", v["n"][0])])
                   for v in folds]
    return dict(cap=l.CAP, meta=meta, cats=cats, grid=grid, files={f: hash_file(f) for f in FILES})


def keys(doc):
    return [(t, j, "catboost") for t in sorted(doc["meta"]) for j in range(3)]


def _job(key, info, cats, grid, trial=None):
    from research.energy255 import data
    from research.gate252 import search
    from research.guarded247.audit import score
    import numpy as np
    t, j, m = key

    def role(z):
        x, y = data.part(t, j, z, info)
        return frame(x, info["groups_x"], cats), y

    train, valid = role(0), role(1)
    paths, models, elapsed = [], [], []
    for p in grid:
        path, model, _, _, ns = search.path(m, p, train, valid, l.CAP)
        paths.append(path)
        models.append(model)
        elapsed.append(ns)
    row = dict(key=list(key), paths=paths, best=int(np.argmin([p["best"] for p in paths])),
               digest=l.signature(paths), clock=[dict(train=elapsed)])
    if trial is None:
        return row
    # Open test arrays only after every validation trajectory and digest matches.
    require(encode(dict(row, clock=trial["clock"])) == encode(trial), "Native refit mismatch")
    x, y = role(2)
    raw = [model.decision_function(x) for model in models]
    scores = [score(y, f) for f in raw]
    results = dict(first=scores[0], best=scores[trial["best"]], mean=score(y, np.mean(raw, axis=0)))
    return dict(key=list(key), valid=row["digest"], scores=scores, results=results)


def decisions(doc, trials):
    require(list(trials) == keys(doc), "Native validation coverage")
    for row in trials.values():
        l.validate(row, doc)
    return dict(plan=hash_file(PLAN), trials=hash_file(TRIALS),
                winners=[v["best"] for v in trials.values()], rules=["first", "best", "mean"])


def validate_fit(r, trial):
    require(r["key"] == trial["key"] and r["valid"] == trial["digest"], "Native validation link")
    scores, results = r["scores"], r["results"]
    require(len(scores) == 6 and set(results) == {"first", "best", "mean"}
            and results["first"] == scores[0] and results["best"] == scores[trial["best"]],
            "Native external choices")
    for x in [*scores, results["mean"]]:
        require(l.digest(x["digest"]) and 0 <= x["loss"] < float("inf")
                and 0 <= x["auc"] <= 1 and 0 <= x["brier"] <= 1, "Invalid external metrics")
    require(results["mean"]["loss"] <= sum(x["loss"] for x in scores)/6 + 1.e-10, "Jensen bound")


def verify():
    """Check all published logs with the standard library, without the input cache."""
    doc = json.loads(PLAN.read_bytes())
    require(doc["files"] == {p: hash_file(p) for p in FILES} and doc["cap"] == l.CAP
            and len(doc["meta"]) == 18, "Native protocol")
    trials = l.read(TRIALS)
    require(LOCK.read_bytes() == encode(decisions(doc, trials)), "Native decisions changed")
    fits = l.read(FITS)
    require(list(fits) == keys(doc), "Native score coverage")
    for k, r in fits.items():
        validate_fit(r, trials[k])
    receipt = dict(lock=hash_file(LOCK), evaluations=hash_file(FITS), paths=6*len(fits))
    if REPLAY.exists():
        require(REPLAY.read_bytes() == encode(receipt), "Native replay changed")
    return receipt


def execute(doc, workers, trials=None, replay=False):
    token = hash_file(PLAN if trials is None else LOCK)
    folder = CACHE / token
    if not replay:
        folder.mkdir(parents=True, exist_ok=True)
    rows = {}

    def accept(k, row):
        require(row["key"] == list(k), "Native key")
        if trials is None:
            l.validate(row, doc)
        else:
            validate_fit(row, trials[k])
        rows[k] = row

    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {}
        for k in keys(doc):
            t, j, m = k
            path = folder / f"{t}-{j}.json"
            if not replay and path.exists():
                accept(k, json.loads(path.read_bytes()))
                continue
            f = pool.submit(_job, k, doc["meta"][t][j], doc["cats"][t], doc["grid"][t][j][m],
                            None if trials is None else trials[k])
            pending[f] = k, path
        for f in as_completed(pending):
            k, path = pending[f]
            row = f.result()
            accept(k, row)
            if not replay:
                tmp = path.with_suffix(".partial")
                tmp.write_bytes(encode(row))
                tmp.replace(path)
            print(len(rows), *k, flush=True)
    require(token == hash_file(PLAN if trials is None else LOCK), "Native lock changed")
    return b"".join(encode(rows[k]) for k in keys(doc))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("plan", "select", "score", "replay", "verify"))
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.phase == "verify":
        print(verify())
        return
    doc = protocol()
    if args.phase in ("plan", "select"):
        OUT.mkdir(exist_ok=True, parents=True)
        save(PLAN, encode(doc))
        print("Native protocol", hash_file(PLAN), "code", doc["files"]["research/energy255/native.py"],
              flush=True)
        if args.phase == "plan":
            return
        save(TRIALS, execute(doc, args.workers))
        require(PLAN.read_bytes() == encode(protocol()), "Native plan drift")
        save(LOCK, encode(decisions(doc, l.read(TRIALS))))
        print("Locked", hash_file(LOCK))
        return
    require(PLAN.read_bytes() == encode(doc), "Native protocol changed")
    trials = l.read(TRIALS)
    require(LOCK.read_bytes() == encode(decisions(doc, trials)), "Invalid decision lock")
    if args.phase == "score":
        save(FITS, execute(doc, args.workers, trials))
    else:
        receipt = verify()
        require(execute(doc, args.workers, trials, True) == FITS.read_bytes(), "Native replay mismatch")
        save(REPLAY, encode(receipt))
    print(verify())


if __name__ == "__main__":
    main()
