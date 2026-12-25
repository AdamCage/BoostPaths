"""057. Evaluate one correction and its matched controls on fresh histories."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import islice
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.special import logit

from . import adaptive, noise_tree, risk_run as base, risk_worlds as w, risk_controls

CFG = json.loads(Path("experiments/057.json").read_bytes())
BASE = ("plain", "shared", "independent", "uniform", "extra", "quadratic")
INTERNAL = (*BASE, *adaptive.MODES)
METHODS = (*INTERNAL, "constant", *CFG["other"])
SOURCES = (
    *base.INPUTS,
    "experiments/057.json",
    "research/protocols/057.md",
    "src/boostpaths/adaptive.py",
    "src/boostpaths/adaptive_run.py",
)


def design():
    if (
        CFG["worlds"] != list(w.WORLDS)
        or CFG["sizes"] != list(w.SIZES)
        or CFG["dimensions"] != list(w.DIMS)
        or CFG["steps"] != list(w.STEPS)
        or CFG["test"] != w.TEST
        or CFG["repeats"] != w.REPS
        or CFG["sample_seed"] != 56_000_000 + 10000 * CFG["series"]
        or set(METHODS)
        != {"adaptive", *CFG["primary"]["right"], *CFG["mechanism"], *CFG["additional"]}
        or tuple(CFG["other"]) != risk_controls.METHODS[:4]
    ):
        raise ValueError("Invalid 057 design")


def history(job):
    world, r = job
    sample = w.draw(world, r, series=CFG["series"])
    seed = CFG["model_seed"] + 100 * w.WORLDS.index(world) + r
    p = sample.prob
    mask = p > 0.1 if world == "rare" else None
    signals = {"null": 0, "linear": 3, "interaction": 3, "additive": 3, "rare": 1, "proxy": 2}[
        world
    ]
    rows, alerts = [], []

    def record(m, z, result=None, eps=None, tau=None):
        for j, t in enumerate(w.STEPS):
            test = z[n : n + w.TEST, j]
            scores = w.measures(p, test)
            if scores["excess"] < -1e-12:
                raise ValueError("Negative excess")
            row = dict(
                world=world,
                repeat=r,
                n=n,
                d=d,
                events=int(y.sum()),
                step=t,
                method=m,
                seed=seed,
                epsilon=eps,
                tau=tau,
                train=w.expected(y, z[:n, j]),
                **scores,
                loss_in=w.expected(p[mask], test[mask]) if mask is not None else None,
                loss_out=w.expected(p[~mask], test[~mask]) if mask is not None else None,
                drift=w.expected(p, z[n + w.TEST :, j]) if sample.drift is not None else None,
            )
            if result is not None:
                row.update({name: getattr(result, name)[j].item() for name in base.KEYS})
                row.update(
                    signal=int(result.feature_counts[j, :signals].sum()),
                    first=int(result.feature_counts[j, 0]),
                    proxies=int(result.feature_counts[j, 2:10].sum()) if world == "proxy" else None,
                )
            rows.append(row)

    for n in w.SIZES:
        for d in w.DIMS:
            x, y = sample.x[:n, :d], sample.y[:n]
            q = np.vstack(
                [x, sample.query[:, :d]] + ([] if sample.drift is None else [sample.drift[:, :d]])
            )
            data = noise_tree.prepare(x, q)
            for m in BASE:
                result = noise_tree.fit(data, y, m, seed, steps=w.STEPS)
                eps = None if m in ("plain", "extra") else 0.10
                tau = 0.25 if m in ("shared", "independent", "quadratic") else None
                record(m, result.logits, result, eps, tau)
            for m in adaptive.MODES:
                name, eps, tau = adaptive.settings(y, m)
                result = adaptive.fit(data, y, m, seed, steps=w.STEPS)
                record(m, result.logits, result, eps, tau if name != "uniform" else None)
            record("constant", np.full((len(q), len(w.STEPS)), logit((y.sum() + 0.5) / (n + 1))))
            with warnings.catch_warnings(record=True) as notes:
                warnings.simplefilter("always")
                for name, z in islice(risk_controls.controls(x, y, q, seed, w.STEPS), 4):
                    record(name, z)
            alerts.extend(dict(n=n, d=d, message=str(note.message)) for note in notes)
    return dict(world=world, repeat=r, rows=rows, warnings=alerts)


def run(out, jobs):
    design()
    out.mkdir(exist_ok=True, parents=True)
    metadata = base.metadata()
    metadata.update(stage=57, inputs={name: base.digest(name) for name in SOURCES})
    stamp = base.literal(metadata)
    file = out / "run.json"
    if file.exists() and file.read_bytes() != stamp:
        raise ValueError("Checkpoint metadata mismatch")
    if not file.exists():
        file.write_bytes(stamp)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = {}
        for job in base.grid():
            dest = out / f"{job[0]}-{job[1]}.json"
            if not dest.exists():
                futures[pool.submit(history, job)] = dest
        print("Pending", len(futures), flush=True)
        for k, fut in enumerate(as_completed(futures), 1):
            dest = futures[fut]
            block = fut.result()
            temp = dest.with_suffix(".tmp")
            temp.write_bytes(base.literal(block))
            temp.replace(dest)
            if k % 24 == 0 or k == len(futures) or block["warnings"]:
                print(k, dest.name, len(block["warnings"]), "warnings", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=10)
    args = parser.parse_args()
    run(args.out, args.jobs)
