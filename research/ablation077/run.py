"""Reproduce the 072 splits and compare reduced versions of PulseBoost."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
from hashlib import sha256
import json
from pathlib import Path
import time

from research.fast076.pilot import warm
from research.sparse072 import panel, run
from research.hybrid071 import analyze, laws
from research.time073.budget import metrics
from boostpaths.pulse import PulseBoost
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


OUT = Path("results/077")
CACHE = Path("outputs/ablation077")
VARIANTS = {"pulse": {}, "add": {"rule": "add"}, "line": {"rule": "line"},
            "every": {"max_gap": 1}, "fixed": {"adaptive": False, "max_gap": 2},
            "no_history": {"history": False}, "no_product": {"max_order": 1}}
SYNTH = {**VARIANTS, "no_projection": {"projection": False}}


def tasks():
    t = panel.tasks()
    return [task for task in t if task not in t[::3]]


def signature():
    h = sha256(run.version("transfer").encode())
    for name in ("pulse", "pulse_kernel"):
        h.update(Path(f"src/boostpaths/{name}.py").read_bytes().replace(b"\r\n", b"\n"))
    h.update(json.dumps(SYNTH, sort_keys=True).encode())
    return h.hexdigest()


def measure(task, seed, name, version, replay=False):
    target = CACHE / f"{task}-{seed}-{name}.json"
    if not replay and target.exists():
        r = json.loads(target.read_text())
        if version != r["version"]:
            raise ValueError(f"Stale {target}")
        return r
    x, y, test, yt = panel.load_split(task, seed)
    train, val = run.run.inner_split(x, seed)
    start, wall = time.process_time(), time.perf_counter()
    model = PulseBoost(random_state=seed, **VARIANTS[name]).fit(x, y, validation_indices=val)
    cpu, wall = time.process_time()-start, time.perf_counter()-wall
    start = time.perf_counter()
    pred = model.decision_function(test)
    predict = time.perf_counter()-start
    steps = model.estimators_[1].steps_
    row = dict(task=task, seed=seed, model=name, **metrics(pred, yt), stage="transfer",
               data_hash=run.run.digest(x, y, test, yt, train, val), version=version,
               n_train=len(y), n_test=len(yt), features=x.shape[1], cpu=cpu, wall=wall,
               predict=predict, rounds=model.rounds_.tolist(), weights=model.weights_.tolist(),
               evaluated=list(map(len, model.validation_curves_)), probes=sum(s.searched for s in steps),
               added=sum(s.share > 0 for s in steps), pruned=sum(s.removed > 0 for s in steps),
               both=sum(s.share > 0 and s.removed < 1 for s in steps),
               counts=Counter(s.challenger.kind if s.challenger else "tree" for s in steps))
    if not replay:
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(row, sort_keys=True, allow_nan=False))
        tmp.replace(target)
    return row


def mechanism(law, i, name):
    x, y, test, p, truth = laws.generate(i, law)
    seed = 710810 + i
    train, val = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=seed)
    order = np.concatenate((train, val))
    x, y = x[order], y[order]
    val = np.arange(len(train), len(y))
    m = PulseBoost(random_state=seed, **SYNTH[name]).fit(x, y, validation_indices=val)
    path = m.estimators_[1]
    result = laws.recovery(path, truth)
    return dict(law=law, repeat=i, method=name, seed=seed, oracle=laws.loss(p, p),
                loss=laws.loss(p, m.predict_proba(test)[:, 1]), truth=laws.encode(sorted(truth)),
                rounds1=m.rounds_[0], rounds2=m.rounds_[1], weight2=m.weights_[1],
                probes=sum(s.searched for s in path.steps_), **result)


def save(table, name, build):
    blob = table.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
    file = OUT / (name + ".csv")
    if build:
        file.write_bytes(blob)
    elif blob != file.read_bytes():
        raise ValueError(f"Wrong summary in {file}")


def report(rows, build):
    with gzip.open("results/072/runs.jsonl.gz", "rt") as file:
        old = [r for r in map(json.loads, file) if r["stage"] == "transfer" and r["task"] in tasks()]
    methods = list(VARIANTS) + list(run.METHODS)
    expected = {("transfer", t, s, m) for t in tasks() for s in run.SEEDS for m in methods}
    identities = {("transfer", t, s): set() for t in tasks() for s in run.SEEDS}
    for r in old + rows:
        identities["transfer", r["task"], r["seed"]].add(r["data_hash"])
    if any(len(v) != 1 for v in identities.values()):
        raise ValueError("Unmatched data")
    analyze.check(old, {k for k in expected if k[-1] in run.METHODS},
                  {"transfer": run.version("transfer")})
    analyze.check(rows, {k for k in expected if k[-1] in VARIANTS}, {"transfer": signature()})
    for r in rows:
        if not (0 <= r["both"] <= r["added"] <= r["probes"] <= r["rounds"][1]
                and 0 <= r["pruned"] <= r["probes"]):
            raise ValueError("Inconsistent probes")
    table, effects = analyze.estimates(pd.DataFrame(rows + old), "pulse", run.run.BASELINES)
    scores = table.pivot(index="task", columns="model", values="logloss")
    for idx, m in enumerate(effects.model):
        if m not in run.run.BASELINES and m != "pulse":
            level = 1 - 0.05/(len(methods)-4)
            d = scores.pulse - scores[m]
            effects.loc[idx, ["level", "low", "high", "upper_1pct"]] = [
                level, *analyze.interval(d, level), analyze.interval(d+0.01*scores[m], level)[1]]
    save(table, "tasks", build)
    save(effects, "effects", build)
    print(effects.round(6).to_string(index=False))


def synthetic_report(table, build):
    prior = pd.read_csv("results/072/laws.csv", keep_default_na=False)
    cols = ["law", "repeat", "seed", "truth"]
    keys = prior[cols].drop_duplicates()
    joined = table.fillna({"truth": ""}).merge(keys, on=cols, validate="many_to_one")
    expected = {(law, i, m) for law in laws.LAWS for i in laws.REPEATS for m in SYNTH}
    if set(zip(joined.law, joined["repeat"], joined.method)) != expected or len(joined) != len(expected):
        raise ValueError("Missing or repeated scenario")
    if (joined.loss < joined.oracle - 1e-10).any() or not np.isfinite(joined.loss).all():
        raise ValueError("Invalid expected loss")
    combo = pd.concat([prior[["law", "method", "loss"]], joined[["law", "method", "loss"]]])
    means = combo.pivot_table(index="law", columns="method", values="loss").reset_index()
    save(means, "mechanisms", build)
    print(means.round(6).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    archive = OUT / "runs.jsonl.gz"
    if not args.build:
        with gzip.open(archive, "rt") as f:
            saved = list(map(json.loads, f))
        report(saved, False)
        synthetic_report(pd.read_csv(OUT / "laws.csv", keep_default_na=False), False)
        if not args.replay:
            return
    warm()
    CACHE.mkdir(parents=True, exist_ok=True)
    order = pd.read_csv("results/072/tasks.csv").groupby("task").cpu.max().sort_values(ascending=False)
    version = signature()
    jobs = [(t, seed, m) for t in order.index if t in tasks() for seed in run.SEEDS for m in VARIANTS]
    with ProcessPoolExecutor(args.workers, initializer=warm) as pool:
        futures = [pool.submit(measure, *j, version, args.replay) for j in jobs]
        syn = [pool.submit(mechanism, law, i, m) for law in laws.LAWS
               for i in laws.REPEATS for m in SYNTH]
        for j, f in enumerate(as_completed(futures + syn)):
            f.result()
            if j % 50 == 0:
                print(j, len(futures + syn), flush=True)
        rows = [f.result() for f in futures]
        table = pd.DataFrame([f.result() for f in syn])
    save(table, "laws", args.build)
    synthetic_report(pd.read_csv(OUT / "laws.csv", keep_default_na=False), args.build)
    if args.replay:
        for a, b in zip(rows, saved, strict=True):
            for k in set(a) - {"cpu", "wall", "predict"}:
                if a[k] != b[k]:
                    raise ValueError((a["task"], a["seed"], a["model"], k))
    else:
        report(rows, True)
        blob = "".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in rows)
        archive.write_bytes(gzip.compress(blob.encode(), mtime=0))


if __name__ == "__main__":
    main()
