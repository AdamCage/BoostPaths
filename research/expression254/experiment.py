"""Protocol-locked train/validation decisions. No test prediction in this module."""

import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
from boostpaths.expression_paths import ExpressionBoost, Expression
from boostpaths.expression_paths.grammar import tolerances
from . import controls, data, dictionary, profile

OUT = Path("results/254")
CACHE = Path("outputs/expression254")
ROOT = Path("research/expression254")
SEEDS = list(range(25401, 25411))
SMALL = ("triple", "quad", "prodtriple", "segment")
LOCAL = (
    "axis-local",
    "ratio-local",
    "local-2",
    "local-3",
    "local-4",
    "global-FE",
    "scaled-fee",
    "shared-pool",
)
GRID = (
    (6, 0.1, 6.0),
    (4, 0.07, 6.0),
    (6, 0.12, 2.0),
    (8, 0.09, 2.0),
    (6, 0.07, 3.0),
    (3, 0.10, 1.0),
)
ROUNDS, PATIENCE = 96, 24
MULTIPLIER = 1.35
CLOCK = time.process_time_ns
BASE = dict(
    min_leaf=8,
    max_bins=128,
    budget=48,
    screen=96,
    finalists=8,
    penalty=0.55,
    positive=False,
    relative=1.0e-12,
    log_candidates=True,
)
LIBS = controls.LIBS


def pack(obj):
    return (
        json.dumps(
            obj,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        ).encode()
        + b"\n"
    )


def sha(b):
    return hashlib.sha256(b).hexdigest()


def write(path, blob):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(blob)
    tmp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def methods(d, small, real):
    if small:
        return ["axis-local", "local-4", "global-FE", "oracle", "full"] + (
            ["forced"] if d.segment is not None else []
        )
    names = [*LOCAL, *controls.HISTORY, *LIBS, *(k + "-FE" for k in LIBS)]
    if d.cats:
        names += [k + "-native" for k in LIBS]
    if not real and d.truth:
        names.append("oracle")
    if d.segment is not None:
        names.append("forced")
    return names


def local_config(method, i):
    if i < len(GRID):
        depth, rate, l2 = GRID[i]
    else:
        rng = np.random.default_rng([254, i])
        depth = int(rng.integers(3, 10))
        rate = float(np.exp(rng.uniform(np.log(0.025), np.log(0.25))))
        l2 = float(np.exp(rng.uniform(np.log(0.25), np.log(32.0))))
    params = dict(BASE, max_depth=depth, learning_rate=rate, l2=l2)
    if method in ("oracle", "full"):
        params["penalty"] = 0.0
        method = "global-FE"
    if method == "forced":
        method = "local-4"
    return dict(params, mode=method)


def description(name, seed, small, d):
    real = name in data.REAL
    roles = {}
    for role in ("train", "valid", "test", "shift"):
        split = getattr(d, role)
        if split is not None:
            roles[role] = dict(
                n=len(split.y),
                **{
                    k: sha(np.ascontiguousarray(v).tobytes())
                    for k, v in vars(split).items()
                    if v is not None
                },
            )
    return dict(
        name=name,
        seed=seed,
        small=small,
        real=real,
        roles=roles,
        names=d.names,
        eligible=d.eligible.tolist(),
        cats=list(d.cats),
        methods=methods(d, small, real),
    )


def code():
    base = Path("src/boostpaths")
    files = [
        ROOT / f
        for f in (
            "plan.md",
            "data.py",
            "dictionary.py",
            "controls.py",
            "experiment.py",
            "profile.py",
            "diagnostics.py",
            "evaluation.py",
            "run.py",
            "pilot.py",
            "figures.py",
            "sources.md",
            "controls.md",
            "diagnostics.md",
        )
    ]
    files += [
        base / f
        for f in (
            "geometry.py",
            "geometry_kernel.py",
            "holdout_data.py",
            "contrast_kernel.py",
            "direction_kernel.py",
            "__init__.py",
        )
    ]
    for folder in ("expression_paths", "cycle_paths", "canopy_paths"):
        files.extend((base / folder).glob("*.py"))
    files.extend(
        [
            Path("env/regularization/uv.lock"),
            Path("env/regularization/pyproject.toml"),
            OUT / "pilot.json",
        ]
    )
    files.extend(Path("tests").glob("test_expression254*.py"))
    return {
        f.as_posix(): sha(f.read_bytes().replace(b"\r\n", b"\n")) for f in sorted(files)
    }


def freeze():
    path = OUT / "protocol.json"
    if path.exists():
        return check()
    cases = {}
    for name in (*data.REAL, *data.SYNTH):
        for small in [False, True] if name in SMALL else [False]:
            for seed in SEEDS[: 3 if name in data.REAL else 10]:
                key = name + ("-small" if small else "") + "-" + str(seed)
                cases[key] = description(
                    name, seed, small, data.load(name, seed, small)
                )
    config = {
        name: [
            controls.config(name, i)
            for i in range(1 if name in controls.HISTORY else 6)
        ]
        for name in controls.HISTORY + LIBS
    }
    full = dict(
        study=254,
        cases=cases,
        code=code(),
        rounds=ROUNDS,
        patience=PATIENCE,
        system=[platform.platform(), platform.processor(), sys.version],
        attempts="fixed=0; real except historical: first over cap excluded, no count cap",
        config=config,
        local=BASE,
        grid=GRID,
        after_grid="seeded by (254, attempt)",
        global_limit=dictionary.LIMITS,
        keep=dictionary.KEEP,
        cpu_factor=MULTIPLIER,
        primary=["axis-local", "global-FE"],
        candidate="local-4",
        metric="natural log loss; conditional expectation for synthetic cases",
        practical=0.002,
        bootstrap=[254007, 20000, 0.95],
        max_cpu_ratio=1.5,
        tie=1.0e-12,
        exclusions=[],
        workers=14,
    )
    write(path, pack(full))
    return check()


def check():
    raw = (OUT / "protocol.json").read_bytes()
    obj = json.loads(raw)
    if obj["code"] != code():
        raise ValueError(
            "Changed inputs or code. Use a separate run directory/checkout."
        )
    return sha(raw), obj["cases"]


def get(case):
    d = data.load(case["name"], case["seed"], case["small"])
    if description(case["name"], case["seed"], case["small"], d) != case:
        raise ValueError("Protocol and arrays differ")
    return d


def family(method):
    return method.removesuffix("-native").removesuffix("-FE")


def global_user(m):
    return m.endswith("-FE")


def train(d, method, i, seed, bank, rounds=ROUNDS, patience=PATIENCE):
    t, v = d.train, d.valid
    X, V = t.X, v.X
    base = family(method)
    seed = seed + 7919 * i
    if base in controls.HISTORY + LIBS:
        if global_user(method):
            tol = tolerances(X)
            X, V = dictionary.extend(X, bank, tol), dictionary.extend(V, bank, tol)
        model = controls.fit(
            base,
            i,
            X,
            t.y,
            V,
            v.y,
            cats=d.cats if method.endswith("-native") else (),
            rounds=rounds,
            patience=patience,
            seed=seed,
        )
    else:
        kw = {}
        if method == "global-FE":
            kw["dictionary"] = bank
        if method == "oracle":
            kw["dictionary"] = [Expression(*k) for k in d.truth if k[0] != "axis"]
        if method == "full":
            kw["dictionary"] = [
                Expression.from_key(k)
                for k in dictionary.universe(d.eligible, seed, True)
            ]
        if method == "forced":
            kw["force_root"] = d.segment
        model = ExpressionBoost(
            **local_config(method, i), n_estimators=rounds, patience=patience, seed=seed
        )
        model.fit(X, t.y, eval_set=(V, v.y), eligible=d.eligible, **kw)
    f = model.decision_function(V)
    loss = float(np.mean(np.logaddexp(0.0, f) - v.y * f))
    if not np.isfinite(loss):
        raise ArithmeticError(method)
    return model, dict(
        i=i,
        validation=loss,
        best=model.best_iteration,
        attempted=model.attempted,
        digest=sha(f.tobytes()),
    )


def warm():
    controls.warm()
    d = data.load("ros", 190)
    bank, _, _ = dictionary.select(d.train.X, d.train.y, d.eligible, 190)
    for name in ("local-4", "global-FE", "lightgbm-FE"):
        train(d, name, 0, 190, bank, rounds=2)


def search(job):
    key, case, protocol = job
    path = CACHE / protocol / "search" / (key + ".json")
    if path.exists():
        state = read(path)
        if state["protocol"] != protocol or state["key"] != key:
            raise ValueError(key)
        return key
    start = CLOCK()
    d = get(case)
    prep = CLOCK() - start
    seed = case["seed"]
    start = CLOCK()
    bank, scores, counts = dictionary.select(d.train.X, d.train.y, d.eligible, seed)
    selection = CLOCK() - start
    order = np.random.default_rng(seed).permutation(case["methods"]).tolist()
    trials = {m: [] for m in order}

    def attempt(m):
        i = len(trials[m])
        start = CLOCK()
        model, log = train(d, m, i, seed, bank)
        del model
        elapsed = CLOCK() - start
        total = (
            trials[m][-1]["total"] if i else prep + selection * global_user(m)
        ) + elapsed
        trials[m].append(dict(log, cpu=elapsed, total=total, peak=profile.memory()[0]))

    for m in order:
        attempt(m)
    tuned = [m for m in order if case["real"] and m not in controls.HISTORY]
    cap = int(MULTIPLIER * max(trials[m][0]["total"] for m in tuned)) if tuned else None
    choices = {}
    for m in tuned:
        while trials[m][-1]["total"] <= cap:
            attempt(m)
        choices[m] = min(trials[m][:-1], key=lambda t: t["validation"])["i"]
    state = dict(
        key=key,
        protocol=protocol,
        prep=prep,
        selection=selection,
        bank=[e.key for e in bank],
        scores=scores,
        counts=counts,
        order=order,
        trials=trials,
        choices=choices,
        cap=cap,
    )
    write(path, pack(state))
    return key


def seal(protocol, cases):
    import gzip

    part = [
        (CACHE / protocol / "search" / (key + ".json")).read_bytes()
        for key in sorted(cases)
    ]
    for key, line in zip(sorted(cases), part):
        s = json.loads(line)
        if (
            s["key"] != key
            or s["protocol"] != protocol
            or sorted(s["trials"]) != sorted(cases[key]["methods"])
        ):
            raise ValueError(key)
    blob = gzip.compress(b"".join(part), compresslevel=6, mtime=0)
    path = OUT / "decisions.jsonl.gz"
    if path.exists() and path.read_bytes() != blob:
        raise ValueError("Cannot replace sealed decisions")
    write(path, blob)
    write(OUT / "decisions.sha256", (sha(blob) + "  decisions.jsonl.gz\n").encode())
