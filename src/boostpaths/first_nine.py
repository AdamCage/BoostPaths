"""Protocol 020. Review the first nine before any new outcomes are available."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import platform

import numpy as np
from scipy.special import expit
from sklearn.ensemble import ExtraTreesRegressor

from . import historical_budget as hb
from . import rollout as rt
from . import rollout_io as io
from .cli import dump, now, sha

LEARNED = ("context", "ordered", "permuted")
METHODS = (*LEARNED, "challenger", "forest", *rt.DIRECT)
PAIRS = (("challenger", "ratio"), ("challenger", "ordered"), ("forest", "challenger"),
         ("ordered", "context"), ("ordered", "permuted"), ("ordered", "ratio"))


def snapshot():
    parent, basis = io.snapshot("019")
    params = Path("experiments/020.json")
    cfg = {**parent, **io.read(params)}
    if cfg["id"] != "020" or cfg["early"] != 9:
        raise ValueError("Invalid protocol")
    names = (params, Path(cfg["protocol"]), Path("src/boostpaths/first_nine.py"))
    hashes = {**basis["inputs"], **{f.as_posix(): sha(f) for f in names}}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return cfg, dict(inputs=hashes, protocol_sha256=digest)


def risk(query, law, signs):
    if law == "credit":
        return rt.probability(query, signs)
    if law != "threshold":
        raise ValueError("Unknown risk mechanism")
    a, b, _, d, e, f = query.x[:, :6].T
    z = (-2.8 + 1.2*(b > .55) + 1.1*((a > .18) & (d < .10))
         + .9*((e < 1.3) & (f < .45)) + .7*(d < 0))
    dose = sum(s * np.clip(query.amount/c - 1., 0., 1.)
               for s, c in zip(signs, (12.5, 25.), strict=True))
    return expit(z + np.log(2.)*dose)


def history(cfg, rep, law):
    old, warm, source, first = (rt.requests(cfg, rep, i) for i in range(4))

    def observe(i, group):
        u = np.random.default_rng([cfg["seed"], rep, i, 33]).random(len(group.x))
        return (u < risk(group, law, (1, 0))).astype(np.int8)

    before = rt.append(rt.Labeled(old.x, observe(0, old)), warm, observe(1, warm))
    y = observe(2, source)
    combined = rt.append(before, source, y)
    recent = rt.Labeled(combined.x[-cfg["window"]:], combined.y[-cfg["window"]:])
    return before, source, y, recent, first


def forecast(cfg, alg, rng, before, source, y, recent, first):
    """No risk law or test outcomes enter the models. Pick requests before evaluation."""
    previous = rt.fit_booster(cfg, alg, before, rng.initial)
    train = rt.inputs_for(alg, previous, before.x, source, 12.5, rng.initial_permutation)
    diag = rt.fit_diagnostics(cfg["regressor"], rng.learner, train, y, methods=LEARNED)
    current = rt.fit_booster(cfg, alg, recent, rng.current)
    inputs = rt.inputs_for(alg, current, recent.x, first, 25., rng.current_permutation)
    scores, _ = rt.predict(diag, inputs)
    logistic = hb.challenger(cfg, source, y, first)
    forest = ExtraTreesRegressor(**cfg["regressor"], n_jobs=1, random_state=rng.learner)
    forest.fit(hb.logistic_inputs(source, 12.5), y)
    trees = forest.predict(hb.logistic_inputs(first, 25.))
    scores.update(challenger=abs(logistic-inputs.q), forest=abs(trees-inputs.q))
    if not np.isfinite(np.stack(list(scores.values()))).all():
        raise ValueError("Nonfinite diagnostic")
    selected = {m: int(np.argmax(scores[m])) for m in METHODS}
    return inputs.q, logistic, trees, scores, selected


def task(args):
    cfg, alg, rep, law = args
    data = history(cfg, rep, law)
    first = data[-1]
    q, logistic, trees, scores, selected = forecast(cfg, alg, rt.seeds(cfg, rep), *data)
    tags = dict(algorithm=alg, replicate=rep, law=law)
    truth, winners, hits, regrets = {}, {}, [], []
    for world in cfg["scenarios"]:
        p = risk(first, law, cfg["worlds"][world])
        error = abs(q-p)
        best = int(np.argmax(error))
        winners[world] = best
        truth[world] = p
        hits.append({**tags, "world": world, "k": 1, "best": best,
                     **{m: int(i == best) for m, i in selected.items()}})
        regrets.append({**tags, "world": world,
                        **{m: error[best]-error[i] for m, i in selected.items()}})
    rows = [{**tags, "row": i, "revenue": first.revenue[i], "q": q[i],
             "logistic": logistic[i], "trees": trees[i],
             **{f"p_{w}": truth[w][i] for w in truth},
             **{m: scores[m][i] for m in METHODS}} for i in range(len(q))]
    choices = {**tags, "switched": int(winners["repeat"] != winners["fade"]), **selected}
    return rows, choices, hits, regrets


def calculate(cfg, jobs):
    tasks = [(cfg, a, r, w) for a, r, w in product(cfg["algorithms"], range(cfg["replicates"]),
                                                 cfg["laws"])]
    scores, choices, hits, regrets = [], [], [], []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, (rows, selected, h, gaps) in enumerate(pool.map(task, tasks), 1):
            scores.extend(rows)
            choices.append(selected)
            hits.extend(h)
            regrets.extend(gaps)
            if i % 96 == 0:
                print(i, "/", len(tasks), flush=True)
    summary = io.summaries(cfg, hits, ("law", "world"), METHODS, PAIRS)
    for law, world in product(cfg["laws"], cfg["scenarios"]):
        group = summary[law+"_"+world]
        group["regret"] = {m: float(np.mean([r[m] for r in regrets
                                              if r["law"] == law and r["world"] == world]))
                           for m in METHODS}
        group["switched"] = float(np.mean([r["switched"] for r in choices if r["law"] == law]))
    tables = dict(metrics=hits, choices=choices, scores=scores, regret=regrets)
    primary = summary["threshold_repeat"]["contrasts"]["challenger_ratio"]
    return tables, primary, summary


def run(action, out, jobs):
    cfg, basis = snapshot()
    lock = out / "protocol.lock.json"
    if action == "freeze":
        out.mkdir(exist_ok=True, parents=True)
        if any(out.iterdir()):
            raise ValueError("Choose an empty directory")
        dump(lock, dict(frozen_utc=now(), **basis))
        print("Frozen", basis["protocol_sha256"])
        return
    frozen = io.read(lock)
    if any(frozen[k] != v for k, v in basis.items()):
        raise ValueError("Frozen protocol differs")
    if action == "run" and any(p != lock for p in out.iterdir()):
        raise ValueError("Use a fresh frozen directory")
    started = now()
    tables, primary, summary = calculate(cfg, jobs)
    if snapshot()[1] != basis:
        raise ValueError("Protocol changed during the experiment")
    hashes = {}
    for name, data in io.payloads(tables, {}):
        path = out / name
        if action == "run":
            path.write_bytes(data)
        elif path.read_bytes() != data:
            raise ValueError(f"{name} differs from refits")
        hashes[name] = sha(path)
    contents = dict(id=cfg["id"], protocol_sha256=basis["protocol_sha256"],
                    protocol_lock_sha256=sha(lock), files=hashes, primary=primary, outcome=summary)
    manifest = out / "manifest.json"
    if action == "run":
        dump(manifest, dict(started_utc=started, finished_utc=now(), jobs=jobs,
                            python=platform.python_version(), **contents))
    else:
        saved = io.read(manifest)
        if any(saved[k] != v for k, v in contents.items()):
            raise ValueError("Numerical comparison differs")
    print(action, primary)


if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "verify"))
    parser.add_argument("--out", type=Path, default=Path("results/020"))
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    run(args.action, args.out, args.jobs)
