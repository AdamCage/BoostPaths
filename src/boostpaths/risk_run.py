"""056. Checkpoint one complete history (six paired size/dimension cells) at a time."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import warnings

import numpy as np
from scipy.special import logit

from . import noise_tree as tree, risk_controls, risk_worlds as w

CONFIG = json.loads(Path("experiments/056.json").read_bytes())
METHODS = (*tree.MODES, "constant", *risk_controls.METHODS)
KEYS = (
    "trees",
    "leaves",
    "splits",
    "changed",
    "queue_changed",
    "q_best",
    "q_selected",
    "queue_q_best",
    "admitted",
    "candidates",
    "scanned",
    "rejected",
)
INPUTS = (
    "experiments/056.json",
    "research/protocols/056.md",
    "env/regularization/uv.lock",
    *(
        f"src/boostpaths/{m}.py"
        for m in ("noise_kernel", "noise_tree", "risk_worlds", "risk_controls", "risk_run")
    ),
)


def digest(p):
    p = Path(p)
    data = p.read_bytes()
    if p.suffix in (".py", ".md", ".lock", ".json"):
        data = data.replace(b"\r\n", b"\n")
    return sha256(data).hexdigest()


def literal(obj):
    return (json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def check_config():
    for k, v in zip(
        ("worlds", "sizes", "dimensions", "steps", "modes", "other"),
        (w.WORLDS, w.SIZES, w.DIMS, w.STEPS, tree.MODES, ("constant", *risk_controls.METHODS)),
    ):
        if CONFIG[k] != list(v):
            raise ValueError(f"Protocol mismatch {k}")
    if w.TEST != CONFIG["test"] or w.REPS != CONFIG["repeats"]:
        raise ValueError("Study size")


def metadata():
    import lightgbm as lgb

    if hasattr(lgb.basic._LIB, "LGBM_BoostPathsABI"):
        raise ValueError("Use the stock build")
    return dict(
        stage=56,
        inputs={name: digest(name) for name in INPUTS},
        python=platform.python_version(),
        system=platform.system(),
        binary=digest(lgb.basic._LIB._name),
        versions={
            k: version(k)
            for k in ("numpy", "scipy", "scikit-learn", "lightgbm", "catboost", "xgboost", "numba")
        },
    )


def grid():
    return [(world, r) for r in range(w.REPS) for world in w.WORLDS]


def one_cell(sample, world, repeat, n, d):
    seed = CONFIG["model_seed"] + 100 * w.WORLDS.index(world) + repeat
    x, y = sample.x[:n, :d], sample.y[:n]
    q = np.vstack(
        [x, sample.query[:, :d]] + ([] if sample.drift is None else [sample.drift[:, :d]])
    )
    data = tree.prepare(x, q, CONFIG["bins"])
    nsignal = {"null": 0, "linear": 3, "interaction": 3, "additive": 3, "rare": 1, "proxy": 2}[
        world
    ]
    rows = []

    def record(m, z, result=None):
        for j, t in enumerate(w.STEPS):
            test = z[n : n + w.TEST, j]
            values = w.measures(sample.prob, test)
            if values["excess"] < -1e-12:
                raise ValueError("Negative excess risk")
            row = dict(
                world=world,
                repeat=repeat,
                n=n,
                d=d,
                events=int(y.sum()),
                step=t,
                method=m,
                seed=seed,
                train=w.expected(y, z[:n, j]),
                **values,
                drift=None if sample.drift is None else w.expected(sample.prob, z[n + w.TEST :, j]),
            )
            if result is not None:
                row.update({name: getattr(result, name)[j].item() for name in KEYS})
                row.update(
                    signal=int(result.feature_counts[j, :nsignal].sum()),
                    first=int(result.feature_counts[j, 0]),
                    proxies=int(result.feature_counts[j, 2:10].sum()) if world == "proxy" else None,
                )
                if (
                    m in ("shared", "independent", "uniform", "quadratic")
                    and row["q_selected"] < 0.90 * row["queue_q_best"] - 1e-9
                ):
                    raise ValueError("Exceeded global queue bound")
            rows.append(row)

    for mode in tree.MODES:
        result = tree.fit(data, y, mode, seed, steps=w.STEPS, **CONFIG["settings"])
        record(mode, result.logits, result)
    record("constant", np.full((len(q), len(w.STEPS)), logit((y.sum() + 0.5) / (n + 1))))
    messages = []
    controls = risk_controls.controls(x, y, q, seed, w.STEPS)
    for expected in risk_controls.METHODS:
        with warnings.catch_warnings(record=True) as reports:
            warnings.simplefilter("always")
            name, z = next(controls)
        if name != expected:
            raise ValueError("Control order")
        for warn in reports:
            messages.append(
                dict(
                    n=n,
                    d=d,
                    method=name,
                    category=warn.category.__name__,
                    message=str(warn.message),
                )
            )
        record(name, z)
    return rows, messages


def history(job):
    world, r = job
    sample = w.draw(world, r)
    records, alerts = [], []
    for n in w.SIZES:
        for d in w.DIMS:
            rows, notes = one_cell(sample, world, r, n, d)
            records.extend(rows)
            alerts.extend(notes)
    return dict(world=world, repeat=r, rows=records, warnings=alerts)


def run(folder, jobs):
    check_config()
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / "run.json"
    stamp = literal(metadata())
    if file.exists() and file.read_bytes() != stamp:
        raise ValueError("Incompatible checkpoint metadata")
    if not file.exists():
        file.write_bytes(stamp)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = {}
        for job in grid():
            dest = folder / f"{job[0]}-{job[1]}.json"
            if not dest.exists():
                futures[pool.submit(history, job)] = dest
        print("Pending", len(futures), flush=True)
        for k, fut in enumerate(as_completed(futures), 1):
            dest = futures[fut]
            block = fut.result()
            temp = dest.with_suffix(".tmp")
            temp.write_bytes(literal(block))
            temp.replace(dest)
            if k % 12 == 0 or k == len(futures) or block["warnings"]:
                print(k, dest.name, len(block["warnings"]), "warnings", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=10)
    args = parser.parse_args()
    run(args.out, args.jobs)
