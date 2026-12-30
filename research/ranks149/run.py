"""149. Conditional top-k guarantees for the public concentrated model on panel 139."""
from functools import lru_cache
import json
from pathlib import Path

from research.concentrate139 import run as prev
from research.joint115 import run as source
from boostpaths.concentrated import ConcentratedTableBoost
from boostpaths.rank_certificate import RankedTableSnapshot, _test
import numpy as np
import pandas as pd


OUT = Path("results/149")
BUDGETS = (1e-6, .001, .01, .1)
SEED = prev.audit.SEEDS[0]
SLACK = 1e-10
K = 3


@lru_cache(maxsize=1)
def control():
    rows = (prev.OUT/"runs.jsonl").read_bytes().splitlines()
    return {r["task"]: r["fits"][1] for r in map(json.loads, rows) if r["seed"] == SEED}


def jobs():
    return [t for t, s in prev.jobs() if s == SEED]


def signature():
    files = ("research/ranks149/plan.md", "research/ranks149/run.py", "src/boostpaths/rank_certificate.py",
             "src/boostpaths/table_snapshot.py", "src/boostpaths/compiled.py", "results/139/runs.jsonl",
             "results/142/manifest.json", "research/joint115/run.py", "research/concentrate139/run.py")
    if len(jobs()) != 20 or set(jobs()) != set(control()):
        raise ValueError("Missing task")
    return dict(seed=SEED, tasks=jobs(), budgets=list(BUDGETS), previous=prev.signature(),
                model=ConcentratedTableBoost(random_state=SEED).get_params(),
                files={p: source.hash_file(p) for p in files})


def audit(small, sample, refs, original, original_phi):
    phi, flags, simple, fields, reconstruction = [], [], [], [], []
    for ref in refs:
        base, effects, ids, ok, _ = small.top_set(sample, k=K, reference=ref, slack=SLACK)
        _, per_field, _ = _test(effects, K, small.field_bounds_, {}, SLACK)
        ranked = np.sort(abs(effects))[:, ::-1]
        crude = ranked[:, K-1]-ranked[:, K] > 4*small.radius_+SLACK
        reconstruction.append(float(abs(base+effects.sum(1)-original).max()))
        flags.extend(ok)
        simple.extend(crude)
        fields.extend(per_field)
        phi.append(effects)
    phi = np.vstack(phi)
    simple, fields, flags = map(np.array, (simple, fields, flags))
    def top(z):
        return np.sort(np.argsort(-abs(z), axis=1, kind="stable")[:, :K])
    unchanged = (top(phi) == top(original_phi)).all(1)
    if np.any((simple | fields | flags) & ~unchanged) or np.any((simple & ~fields) | (fields & ~flags)):
        raise ValueError("Wrong or non-nested top-set certificate")
    diff = phi-original_phi
    error = float(abs(diff).max())
    violation = max(0., float((abs(diff)-small.field_bounds_).max()))
    for i, j in zip(*np.triu_indices(diff.shape[1], 1), strict=True):
        common = small._common.get((i, j), (0., 0.))
        for sign, correction in zip((-1, 1), common, strict=True):
            bound = small.field_bounds_[i]+small.field_bounds_[j]-correction
            violation = max(violation, float(np.max(abs(diff[:, i]+sign*diff[:, j]))-bound))
    return dict(n=len(phi), simple=int(simple.sum()), fields=int(fields.sum()), pair=int(flags.sum()),
                same=int(unchanged.sum()), phi_error=error, violation=violation,
                check=max(reconstruction), digest=source.digest(phi, flags, simple, fields, unchanged))


def fit(task):
    cfg = prev.bench.locked(False)[0]
    meta, data, _ = prev.bench.prepare(task, SEED, task in cfg["categorical_tasks"])
    if meta != cfg["splits"][task][str(SEED)]:
        raise ValueError("Inputs changed")
    x, y, test, yt, tr, val, g, _ = data
    m = ConcentratedTableBoost(random_state=SEED)
    splits = [prev.bench.previous.split(x, y, s)[1] for s in m.seeds()]
    m.fit(x, y, validation_splits=splits, groups=g)
    raw = m.decision_function(test)
    prior = control()[task]
    if (prev.bench.digest(raw) != prior["raw_hash"] or prior["model"] != "concentrated"
            or not meta["groups"] > K):
        raise ValueError("Original model mismatch")
    sample, refs = test[:32], x[:4]
    baseline = np.vstack([m.explain(sample, reference=r, groups=g)[1] for r in refs])
    records = []
    for b in BUDGETS:
        snap = RankedTableSnapshot(budget=b).capture(m, groups=g)
        f = snap.decision_function(test)
        info = audit(snap, sample, refs, f[:32], baseline)
        records.append(dict(budget=b, paths=len(snap.retained_), rounds=int(sum(snap.rounds_)), radius=snap.radius_,
                            logit_error=float(abs(f-raw).max()), logloss=prev.bench.previous.metrics(f, yt)["logloss"],
                            **info))
    return dict(task=task, raw_hash=prior["raw_hash"], groups=meta["groups"], logloss=prior["logloss"],
                paths=len(m.estimators_), rounds=int(sum(m.rounds_)), results=records)


def tables(rows):
    results = []
    for task, r in zip(jobs(), rows, strict=True):
        if r["task"] != task or r["raw_hash"] != control()[task]["raw_hash"]:
            raise ValueError("Missing model")
        for b, a in zip(BUDGETS, r["results"], strict=True):
            if (a["budget"] != b or a["n"] != 128
                    or not 0 <= a["simple"] <= a["fields"] <= a["pair"] <= a["same"] <= a["n"]
                    or not 0 <= a["radius"] <= b or not 0 <= a["logit_error"] <= a["radius"]+1e-9
                    or not 0 <= a["phi_error"] <= 2*a["radius"]+1e-9
                    or not 0 <= a["violation"] <= 1e-9 or not 0 <= a["check"] <= 1e-9
                    or abs(a["logloss"]-r["logloss"]) > a["radius"]+1e-9):
                raise ValueError("Certificate discrepancy")
            results.append(dict(task=task, changed=a["paths"] < r["paths"], saved=1.-a["rounds"]/r["rounds"],
                                groups=r["groups"], delta=a["logloss"]-r["logloss"],
                                **{k: v for k, v in a.items() if k != "digest"}))
    tasks = pd.DataFrame(results)
    def summary(df):
        out = df.groupby("budget", as_index=False).agg(
            {**dict.fromkeys(("n", "simple", "fields", "pair", "same", "changed"), "sum"),
             **dict.fromkeys(("delta", "paths", "saved"), "mean"),
             **dict.fromkeys(("logit_error", "phi_error", "violation", "check"), "max")})
        out["coverage"] = out.pair/out.n
        return out
    return dict(tasks=tasks, means=summary(tasks), pruned=summary(tasks[tasks.changed]))


if __name__ == "__main__":
    source.run(OUT, signature, jobs, fit, tables)
