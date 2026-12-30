"""158. Re-run the mobility controls at 192 steps, auditing the 48-step histories."""
import gc
import json
from pathlib import Path
import subprocess
import sys

from research.branch156 import run as branch
from boostpaths.branch_table import BranchTableBoost, PATHS
import numpy as np
import pandas as pd
from scipy.special import expit

OUT = Path("results/158")
million, source, prev = branch.million, branch.source, branch.prev
bench, digest = million.bench, million.old.digest
SEED = million.SEED
TASK = prev.SPECIAL
LIMIT, SHORT = 192, 48
LIBS = million.old.LIBS
ARMS = branch.ARMS
METHODS = (*LIBS, *ARMS)
METRICS = ("logloss", "brier", "auc")


def jobs():
    return list(METHODS)


def references():
    original = prev.reference()
    short = {n: original[n] for n in LIBS}
    for r in million.old.race.read(branch.OUT/"runs.jsonl"):
        if r["task"] == TASK:
            if r["model"] in short:
                raise ValueError("Duplicate prior estimator")
            short[r["model"]] = r
    designs = {r["design"] for r in million.old.race.read(prev.OUT/"runs.jsonl") if r["task"] == TASK}
    if (set(short) != set(METHODS) or len(designs) != 1
            or any(short[n]["design"] not in designs for n in ARMS)
            or any(r["evaluated"] != [SHORT]*6 for r in short.values())):
        raise ValueError("Different historical settings or data")
    return short, designs.pop()


def signature():
    earlier = branch.signature()
    if earlier != json.loads((branch.OUT/"protocol.json").read_bytes()) or earlier["limit"] != SHORT:
        raise ValueError("Changed experiment 156")
    old = json.loads((million.OUT/"protocol.json").read_bytes())
    settings = {n: bench.configs(n, old["data"]["inner"], SEED) for n in LIBS}
    settings.update({n: BranchTableBoost(n_estimators=LIMIT, local=n == "local",
                                         random_state=SEED).get_params() for n in ARMS})
    if (any(settings[n] != old["settings"][n] or len(settings[n]) != 6 for n in LIBS)
            or bench.baselines.PATIENCE != 50 or any(settings[n]["patience"] != 50 for n in ARMS)):
        raise ValueError("Changed six-path controls")
    paths = ("research/budget158/run.py", "research/budget158/plan.md", "research/joint115/run.py",
             "research/branch156/run.py", "research/partition155/run.py", "research/million151/run.py",
             "research/million151/panel.py", "research/hybrid071/baselines.py",
             "research/holdout100/bench.py", "research/sparse072/controls.py",
             "src/boostpaths/branch_table.py", "src/boostpaths/partition_table.py",
             "src/boostpaths/pathcontrast.py", "results/156/protocol.json", "results/156/runs.jsonl",
             "results/155/protocol.json", "results/155/runs.jsonl", "results/151/protocol.json",
             "results/151/runs.jsonl", "env/regularization/uv.lock")
    return dict(seed=SEED, task=TASK, design=references()[1], data=old["data"], settings=settings,
                limit=LIMIT, patience=50, order=jobs(), env=million.old.race.environment(),
                files={p: source.hash_file(p) for p in paths})


def train(name, x, y, tr, val, cap):
    if name in ARMS:
        model = BranchTableBoost(n_estimators=cap, random_state=SEED, local=name == "local")
        model.fit(x, y, validation_indices=val)
        curves = model.validation_curves_
        rounds, weights = model.rounds_, model.weights_
        if [len(path[-1]) for path in model.estimators_] != rounds.tolist():
            raise ValueError("Unexpected branch refit lengths")
    elif name in LIBS:
        # Same training calls as 100/151. Keep access to curves for prefix auditing.
        configs = bench.configs(name, len(tr), SEED)
        inner, valid = (x[tr], y[tr]), (x[val], y[val])
        curves = []
        for cfg in configs:
            tuned, curve = bench.baselines._train(name, cfg, *inner, cap, valid)
            curves.append(np.asarray(curve, dtype=float))
            del tuned
        del inner, valid
        rounds, weights = bench.path_weights(curves, len(val))
        paths = tuple(bench.baselines._train(name, cfg, x, y, int(n))[0]
                      for cfg, n in zip(configs, rounds, strict=True))
        model = bench._Control(name, paths, weights)
    else:
        raise ValueError("Unknown estimator")
    if len(curves) != 6 or not all(c.ndim == 1 and np.isfinite(c).all() for c in curves):
        raise ValueError("Invalid six-path validation curves")
    return model, curves, rounds, weights


def diagnostics(curves, rounds, weights, n_valid):
    lengths, mass = bench.path_weights(curves, n_valid)
    np.testing.assert_array_equal(lengths, rounds)
    np.testing.assert_array_equal(mass, weights)
    initial = [c[:SHORT] for c in curves]
    old_n, old_w = bench.path_weights(initial, n_valid)
    return dict(rounds=lengths.tolist(), weights=mass.tolist(), evaluated=list(map(len, curves)),
                curves_hash=digest(*curves), first_hash=digest(*initial),
                first_rounds=old_n.tolist(), first_weights=old_w.tolist(),
                best_rounds=[int(np.argmin(c))+1 for c in curves],
                min_loss=[float(np.min(c)) for c in curves])


def measure(name):
    cfg = json.loads((OUT/"protocol.json").read_bytes())
    if name not in METHODS or cfg != signature():
        raise ValueError("Changed protocol")
    toy = np.random.default_rng(42).standard_normal((300, 16))
    warm = train(name, toy, np.arange(300) % 2, np.arange(60, 300), np.arange(60), 3)[0]
    warm.decision_function(toy[:8])
    if name in ARMS:
        warm.explain(toy[:4])
    del warm, toy
    x, y, test, yt, tr, val = million.panel.load()
    design = digest(x, y, test, yt, tr, val)
    if (design != cfg["design"] or len(tr) != cfg["data"]["inner"] or len(val) != cfg["data"]["valid"]
            or len(yt) != cfg["data"]["test"] or not np.array_equal(tr, np.setdiff1d(np.arange(len(y)), val))):
        raise ValueError("Changed mobility split")
    gc.collect()
    (model, curves, n, w), cpu, _ = million.TIMED(train, name, x, y, tr, val, LIMIT)
    peak = million.old.large.peak_mib()
    raw, pred, _ = million.TIMED(model.decision_function, test)
    if raw.shape != yt.shape or not np.isfinite(raw).all():
        raise ValueError("Wrong logits")
    np.testing.assert_allclose(model.predict_proba(test[:8]), np.column_stack((expit(-raw[:8]), expit(raw[:8]))),
                               rtol=0., atol=1e-12)
    row = dict(task=TASK, seed=SEED, model=name, design=design, cpu=cpu, predict=pred, rss=peak,
               raw_hash=digest(raw), **diagnostics(curves, n, w, len(val)), **bench.previous.metrics(raw, yt))
    if name in ARMS:
        (base, phi), cost, _ = million.TIMED(model.explain, test[:8], reference=x[0], groups=np.arange(x.shape[1]))
        row.update(error=float(abs(base+phi.sum(1)-raw[:8]).max()), phi_hash=digest(phi), explain=cost,
                   **branch.structure(model))
    if digest(x, y, test, yt, tr, val) != design:
        raise ValueError("Changed inputs")
    return row


def fit(name):
    p = subprocess.run([sys.executable, "-m", "research.budget158.run", "--task", name],
                       capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if p.returncode:
        raise RuntimeError(f"{name} failed: {p.stderr[-2500:]}")
    print(name, flush=True)
    return json.loads(p.stdout.strip().splitlines()[-1])


def validate(row, ref, design):
    name = row["model"]
    if (row["task"] != TASK or row["seed"] != SEED or row["design"] != design
            or name != ref["model"] or row["first_hash"] != ref["curves_hash"]
            or row["first_rounds"] != ref["rounds"] or row["first_weights"] != ref["weights"]):
        raise ValueError(f"{name} differs from the original 48-round history")
    if (not all(bench.previous._hash_ok(row[k]) for k in ("curves_hash", "pred_hash", "raw_hash"))
            or not all(0 <= row[k] < np.inf for k in ("logloss", "cpu", "predict", "rss"))
            or not 0 <= row["auc"] <= 1 or not 0 <= row["brier"] <= 1
            or not bench._probabilities(row["weights"], 6)
            or any(len(row[k]) != 6 for k in ("evaluated", "rounds", "best_rounds", "min_loss"))
            or not all(1 <= n <= count <= LIMIT and 1 <= best <= count and count >= SHORT
                       and 0 <= loss < np.inf for n, count, best, loss in zip(
                           row["rounds"], row["evaluated"], row["best_rounds"], row["min_loss"]))):
        raise ValueError("Invalid selected lengths or scores")
    if name in ARMS:
        if (len(row["structure"]) != 6 or not 0 <= row["weighted"] <= 1.+1e-12
                or not bench.previous._hash_ok(row["phi_hash"]) or not 0 <= row["error"] <= 1e-8
                or any(not 0 <= s["continued"] <= s["different"] <= s["levels"] <= len(path[0])*n
                       or (name == "shared" and s["different"]) for s, n, path in zip(
                           row["structure"], row["rounds"], PATHS, strict=True))):
            raise ValueError("Invalid route counts or explanation")


def tables(rows):
    if [r["model"] for r in rows] != jobs():
        raise ValueError("Incomplete panel")
    refs, design = references()
    summary, paths, geometry = [], [], []
    for row in rows:
        name = row["model"]
        ref = refs[name]
        validate(row, ref, design)
        summary.append(dict(model=name, **{k: row[k] for k in METRICS},
                            prior_loss=ref["logloss"], change=row["logloss"]-ref["logloss"],
                            evaluated=sum(row["evaluated"]), steps=sum(row["rounds"]),
                            at_cap=row["rounds"].count(LIMIT), fit_cpu=row["cpu"],
                            predict_cpu=row["predict"], peak_mib=row["rss"]))
        for i in range(6):
            paths.append(dict(model=name, path=i+1, evaluated=row["evaluated"][i],
                              best=row["best_rounds"][i], min_loss=row["min_loss"][i],
                              rounds=row["rounds"][i], weight=row["weights"][i],
                              initial_rounds=ref["rounds"][i], initial_weight=ref["weights"][i]))
        if name in ARMS:
            geometry.append(dict(model=name, weighted=row["weighted"], error=row["error"],
                                 **{k: sum(s[k] for s in row["structure"])
                                    for k in ("levels", "different", "continued")}))
    means = pd.DataFrame(summary)
    means["prior_rank"] = means.prior_loss.rank()
    means["rank"] = means.logloss.rank()
    losses = means.set_index("model").logloss
    effects = []
    for name in ARMS:
        for other in METHODS:
            if name != other:
                delta = losses[name]-losses[other]
                prior = refs[name]["logloss"]-refs[other]["logloss"]
                effects.append(dict(model=name, reference=other, delta=delta, prior_delta=prior,
                                    shift=delta-prior))
    return dict(means=means, paths=pd.DataFrame(paths), effects=pd.DataFrame(effects),
                geometry=pd.DataFrame(geometry))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--task":
        print(source.encode(measure(sys.argv[2])).decode().strip())
    else:
        source.run(OUT, signature, jobs, fit, tables)
