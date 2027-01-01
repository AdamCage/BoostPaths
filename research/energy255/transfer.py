"""Descriptive transport audit for 255 on exposed development data.

Verification needs results/{249,250,251}/{protocol.json,validation.jsonl,
evaluations.jsonl} pinned in research/gate252/history.py. Building or replaying
also needs their local arrays prepared by shared249, common250 and corner251.
Within each task the three train/validation splits share one external test.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from io import StringIO
from math import isfinite
from statistics import mean, median

from research.capped246.ledger import LIBS, ROOT, encode, path_hash, read, require, save
from research.gate252 import history

OUT = ROOT / "results/255"
FILE = OUT / "transfer.jsonl"
OLD = ("shared", *LIBS)
NEW = ("energy", "subspace")
MODELS = (*NEW, *OLD)


def record(valid, curve, kept, score, display):
    return dict(valid=valid, curve=curve, kept=kept, test=score["digest"], loss=score["loss"],
                design=display["design"], game=display["digest"], error=display["error"],
                size=display["size"], fixed10=display["fixed10"])


def inputs():
    seen = set()
    for series, count in history.COUNTS.items():
        doc, val, test = (history._read(series, f) for f in history.FILES)
        require(len(doc["meta"]) == count, "Panel size")
        for task, splits in sorted(doc["meta"].items()):
            history._design(splits)
            require(task not in seen, "Repeated task")
            seen.add(task)
            for j, info in enumerate(splits):
                paths = {m: val[task, j, m]["paths"][0] for m in history.MODELS}
                fits = {m: test[task, j, m] for m in history.MODELS}
                history._one_split(series, len(set(info["groups_x"])), doc["grid"][task][j],
                                   paths, fits)
                old = {}
                for m in OLD:
                    p = paths[m]
                    first = fits[m]["results"]["first"] if series == 251 else fits[m]["entries"][0]
                    old[m] = record(p["digest"], p["hash"], p["kept"], first["score"], first["display"])
                old["shared"]["tree"] = fits["shared"]["entries"][0]["structure"]["digest"]
                yield (series, task, j), info, old


def rebuild(args):
    from boostpaths.energy_paths import EnergyBoost
    from research.guarded247 import audit
    from research.shared249 import data as a
    from research.common250 import data as b
    from research.corner251 import data as c

    key, info, models = args
    series, task, j = key
    data = {249: a, 250: b, 251: c}[series]
    train, valid, (test, y) = (data.part(task, j, z, info) for z in range(3))
    groups = info["groups_x"]
    for m, params in (("shared", dict(strength=0., feature_fraction=1.)),
                      ("subspace", dict(strength=0.)), ("energy", {})):
        model = EnergyBoost(**params).fit(*train, eval_set=valid, groups=groups)
        raw = model.decision_function(test)
        base, phi, design, errors, _, _ = audit.games(task, m, train[0], test, groups, [model], [model])
        game = audit.explanation(task, base[..., 0], phi[..., 0], raw, design, errors[0])
        result = record(data.digest(model.decision_function(valid[0])),
                        path_hash(model.validation_curve_.tolist()), model.n_estimators_,
                        audit.score(y, raw), game)
        result["tree"] = audit.structure(model)["digest"]
        if m == "shared":
            require(result == models[m], f"Historical axis mismatch {key}: "
                    f"{[k for k in result if result[k] != models[m][k]]}")
        else:
            require(design == models["shared"]["design"], f"Different game {key}")
            models[m] = result
    print("Transfer", *key, flush=True)
    return dict(key=list(key), fields=len(set(groups)), models=models)


def _csv(records):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=tuple(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return stream.getvalue().encode()


def tables(rows):
    tasks = []
    for s, t, j in rows:
        if j != 0:
            continue
        fields = rows[s, t, 0]["fields"]
        item = dict(study=s, task=t, fields=fields)
        for m in MODELS:
            records = [rows[s, t, z]["models"][m] for z in range(3)]
            item[m] = mean(r["loss"] for r in records)
            item[m+"_mass90"] = mean(r["size"]/(32*fields) for r in records)
            item[m+"_fixed10"] = mean(r["fixed10"]/32 for r in records)
        tasks.append(item)
    summary = []
    for panel in ("all", *history.COUNTS):
        data = [u for u in tasks if panel == "all" or u["study"] == panel]
        for m in MODELS:
            delta = [u["energy"]-u[m] for u in data]
            w, l = sum(d < -history.EPS for d in delta), sum(d > history.EPS for d in delta)
            summary.append(dict(study=panel, tasks=len(data), model=m, loss=mean(u[m] for u in data),
                                mass90=mean(u[m+"_mass90"] for u in data),
                                fixed10=mean(u[m+"_fixed10"] for u in data),
                                energy_wins=w, ties=len(data)-w-l, energy_losses=l,
                                mean_energy_minus_model=mean(delta), median_energy_minus_model=median(delta)))
    return {OUT/"transfer.csv": _csv(tasks), OUT/"transfer_summary.csv": _csv(summary)}


def verify():
    rows = read(FILE)
    expected = []
    for key, info, old in inputs():
        expected.append(key)
        fields = len(set(info["groups_x"]))
        models = rows[key]["models"]
        require(rows[key]["fields"] == fields and set(models) == set(MODELS)
                and {m: models[m] for m in OLD} == old, "Archived metrics")
        for m in NEW:
            r = models[m]
            require(all(len(r[k]) == 64 and len(bytes.fromhex(r[k])) == 32
                        for k in ("valid", "curve", "test", "tree", "game"))
                    and r["design"] == old["shared"]["design"] and 1 <= r["kept"] <= 1536
                    and 0 <= r["loss"] and isfinite(r["loss"]) and 0 <= r["error"] < 1.e-8
                    and 0 <= r["size"] <= 32*fields and 0 <= r["fixed10"] <= 32, "Transfer metrics")
    require(list(rows) == expected and len(rows) == 234, "Transfer coverage")
    for path, content in tables(rows).items():
        require(path.read_bytes() == content, f"Transfer table mismatch {path.name}")
    return rows


def build(workers, replay):
    require(FILE.exists() == replay, "Existing output or missing replay source")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(rebuild, inputs()))
    payload = b"".join(map(encode, rows))
    if replay:
        require(FILE.read_bytes().replace(b"\r\n", b"\n") == payload, "Transfer replay mismatch")
    else:
        save(FILE, payload)
        for path, content in tables(read(FILE)).items():
            save(path, content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--replay", action="store_true")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.build or args.replay:
        build(args.workers, args.replay)
    print("Verified", len(verify()), "splits on 78 exposed tasks")
