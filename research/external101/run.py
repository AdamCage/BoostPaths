"""101. Matched six-path explanations on a frozen external panel."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
from hashlib import sha256
import json
from pathlib import Path

# Configure one thread per process before importing numerical libraries.
from research.hybrid071 import run as source
from research.explain079 import attribution as a
from research.compact087.run import oracle
from research.validation078.bench import split
import numpy as np
import pandas as pd
from scipy.stats import t


ROOT = Path("results/101")
PRIOR = Path("results/100")
CACHE = Path("outputs/external101")
ARCHIVE = ROOT / "runs.jsonl.gz"
SEEDS = (100011, 100014)
OWN = ("tail", "compact_six")
LIBS = ("catboost", "lightgbm", "xgboost")
MODELS = (*OWN, *LIBS)
HARM = {"fraction90": 1, "top3": -1, "mask_win": -1}
TABLES = ("tasks", "summary", "effects", "coalitions")


def design(task, x, test, groups):
    """079's random draws, with source-field mapping supplied by the new panel."""
    n, p = test[:a.N_TEST].shape
    labels = np.asarray(groups)
    if (n == 0 or len(x) < 8 or p == 0 or x.shape[1] != p or labels.shape != (p,)
            or labels.dtype.kind not in "iu" or not np.array_equal(
                np.unique(labels), np.arange(len(np.unique(labels))))):
        raise ValueError(f"{task}: invalid group map or insufficient rows")
    labels = labels.astype(np.int64)
    tag = int.from_bytes(sha256(task.encode()).digest()[:4], "little")
    rng = np.random.default_rng([79031, tag])
    ids = rng.choice(len(x), size=8, replace=False)
    fields = np.arange(labels.max()+1)
    order = rng.permuted(np.broadcast_to(fields, (n, 4, 4, len(fields))), axis=-1)
    orders = np.stack((order, order[..., ::-1]), axis=-2)
    random = rng.permuted(np.broadcast_to(fields, (n, 16, len(fields))), axis=-1)
    return a.Design(labels, ids[:4], ids[4:], orders, random[..., :3].copy())


def profile(x, y, test, d):
    n, *_, g = d.orders.shape
    return dict(n=n, groups=g, eligible=g >= 4 and n == a.N_TEST,
                design_hash=source.digest(x, y, test[:n], d.groups, d.background,
                                          d.reserve, d.orders, d.random))


def compactness(phi):
    """No attribution mass earns the conservative score 1. Retain the active count."""
    c = np.cumsum(np.sort(np.abs(phi), axis=1)[:, ::-1], axis=1)
    active = c[:, -1] > a.EPS
    sizes = 1 + (c < .9*c[:, -1:]).sum(axis=1)
    sizes[~active] = phi.shape[1]
    return int(sizes.sum()), int(active.sum())


def triples(phi):
    indices = a.top3(phi)
    values = np.take_along_axis(phi, indices, axis=1)
    # Signed, one-based group IDs. Zero is an empty slot.
    return (np.where(np.abs(values) > a.EPS, np.sign(values), 0)*(indices+1)).astype(int)


def agreement(left, right):
    """Return counts of common groups, common signs, full rows and full-row hits."""
    left, right = np.asarray(left), np.asarray(right)
    if left.ndim != 2 or left.shape != right.shape or left.shape[1] != 3:
        raise ValueError("Expected paired triples")
    valid = (left != 0).all(axis=1) & (right != 0).all(axis=1)
    x, y = left[:, :, None], right[:, None, :]
    hits = ((np.abs(x) == np.abs(y)) & (x != 0)).sum(axis=(1, 2))
    signed = ((x == y) & (x != 0)).sum()
    return int(hits.sum()), int(signed), int(valid.sum()), int(hits[valid].sum())


def exact(model, sample, refs, d, f, base):
    fields, columns, errors = [], [], []
    for r, b in zip(refs, base, strict=True):
        ref, group = model.explain(sample, reference=r, groups=d.groups)
        origin, raw = model.explain(sample, reference=r)
        if group.shape != (len(sample), d.orders.shape[-1]) or raw.shape != sample.shape:
            raise ValueError("Invalid attribution shape")
        # Column IDs need not be adjacent or sorted.
        total = np.zeros_like(group)
        np.add.at(total.T, d.groups, raw.T)
        fields.append(group)
        columns.append(total)
        errors.extend([abs(b-ref), abs(b-origin), np.max(abs(group.sum(axis=1)+ref-f)),
                       np.max(abs(raw.sum(axis=1)+origin-f))])
    if not np.isfinite(errors).all() or max(errors) > 1e-8:
        raise ValueError("Native prediction reconstruction failed")
    checks = {}
    for unit, groups in (("groups", d.groups), ("columns", None)):
        trial = oracle(model, sample[0], refs[0], groups)
        check = {"changed": trial["changed"]}
        if "exact" in trial:
            check["error"] = float(np.max(np.abs(np.array(trial["estimate"])-trial["exact"])))
        checks[unit] = check
    return np.mean(fields, axis=0), np.mean(columns, axis=0), float(max(errors)), checks


def collect(task, seed, method, model, x, y, test, groups):
    """Hook shared with 100. Returns aggregates, signed top groups and checksums."""
    if seed not in SEEDS or method not in MODELS:
        raise ValueError("Unexpected explanation fit")
    d = design(task, x, test, groups)
    meta = profile(x, y, test, d)
    sample, refs = test[:a.N_TEST], x[d.background]
    predict = model.decision_function
    raw = a._predict(predict, test)
    if meta["groups"] == 1:
        f, base = raw[:len(sample)], a._predict(predict, refs)
        halves = np.broadcast_to((f-base.mean())[:, None, None], (len(f), 2, 1))
    else:
        f, base, halves = a.contributions(predict, sample, x, d)
    np.testing.assert_allclose(f, raw[:len(sample)], rtol=0, atol=1e-8)
    error = np.max(np.abs(halves.sum(axis=2)+base.mean()-f[:, None]))
    if not np.isfinite(error) or error > 1e-8:
        raise ValueError("Permutation reconstruction failed")
    phi = halves.mean(axis=1)
    sizes, active = compactness(phi)
    result = dict(**meta, seed=seed, method=method, raw_hash=source.digest(raw),
                  scores_hash=source.digest(f, base, halves), error=float(error),
                  size_sum=sizes, active=active)
    group = None
    if method in OWN:
        group, summed, err, checks = exact(model, sample, refs, d, f, base)
        group_size, group_active = compactness(group)
        result.update(group_error=err, oracle=checks, exact_hash=source.digest(group, summed),
                      exact_size=group_size, exact_active=group_active)
        if meta["eligible"]:
            mass = float(np.abs(group).sum())
            result.update(exact_mass=mass, permutation_gap=float(np.abs(phi-group).sum()),
                          column_gap=float(np.abs(summed-group).sum()),
                          exact_top=triples(group).tolist())
    if meta["eligible"]:
        changes = a.deletion(predict, f, sample, x, d, phi, group)
        score, change, random = a.mask_scores(changes)
        result.update(top=triples(phi).tolist(), mask_hash=source.digest(changes),
                      half_hits=agreement(triples(halves[:, 0]), triples(halves[:, 1]))[0],
                      mask_points=int(round(2*len(f)*4*16*score)),
                      mask_change=change, random_change=random)
        if group is not None:
            result["exact_points"] = int(round(2*len(f)*4*16*a.mask_scores(changes, 17)[0]))
    return result


def _top(explanation, field="top"):
    ids = np.asarray(explanation[field])
    if (ids.shape != (explanation["n"], 3) or ids.dtype.kind != "i"
            or np.any(np.abs(ids) > explanation["groups"])
            or any(len(set(abs(v) for v in row if v)) != np.count_nonzero(row) for row in ids)
            or np.any((ids[:, :-1] == 0) & (ids[:, 1:] != 0))):
        raise ValueError(f"Invalid signed group IDs in {field}")
    return ids


def _ratio(x, y):
    return float(x/y) if y > a.EPS else np.nan


def validate(row, meta):
    """Verify pairing to both archived 100 and newly reconstructed designs."""
    task, seed, name = row["task"], row["seed"], row["model"]
    e = row["explain"]
    if (name not in MODELS or seed not in SEEDS or (e["method"], e["seed"]) != (name, seed)
            or e["raw_hash"] != row["raw_hash"] or row["split_hash"] != meta["splits"][str(seed)]
            or any(row[k] != meta[k] for k in ("data_hash", "groups_hash", "n_test", "n_train", "features"))
            or any(e[k] != meta[k] for k in ("n", "groups", "eligible", "design_hash"))):
        raise ValueError(f"Unpaired measurements on {task}/{seed}/{name}")
    if (len(row["rounds"]) != 6 or len(row["weights"]) != 6 or len(row["evaluated"]) != 6
            or not all(1 <= i <= j <= 768 for i, j in zip(row["rounds"], row["evaluated"]))
            or min(row["weights"]) < 0 or not np.isclose(sum(row["weights"]), 1., atol=1e-10, rtol=0)):
        raise ValueError("Invalid six-path metadata")
    n, g = e["n"], e["groups"]
    if not (0 <= e["error"] <= 1e-8 and 0 <= e["active"] <= n
            and (n-e["active"])*g + e["active"] <= e["size_sum"] <= n*g):
        raise ValueError("Invalid compactness or reconstruction error")
    if name in OWN:
        if not (0 <= e["group_error"] <= 1e-8 and 0 <= e["exact_active"] <= n
                and (n-e["exact_active"])*g + e["exact_active"] <= e["exact_size"] <= n*g):
            raise ValueError("Invalid exact attribution")
        for unit, total in (("columns", row["features"]), ("groups", g)):
            trial = e["oracle"][unit]
            if (not 0 <= trial["changed"] <= total or ("error" in trial) != (trial["changed"] <= 10)
                    or not 0 <= trial.get("error", 0) <= 1e-8):
                raise ValueError("Invalid full-game comparison")
    if e["eligible"]:
        _top(e)
        if not (0 <= e["mask_points"] <= n*128 and 0 <= e["half_hits"] <= n*3
                and 0 <= e["random_change"] < np.inf and 0 <= e["mask_change"] < np.inf):
            raise ValueError("Invalid permutation or masking statistic")
        if name in OWN:
            _top(e, "exact_top")
            if (not 0 <= e["exact_points"] <= n*128 or
                    not all(0 <= e[k] < np.inf for k in ("exact_mass", "permutation_gap", "column_gap"))):
                raise ValueError("Invalid native statistics")


def pair(first, second):
    e, f = first["explain"], second["explain"]
    n, g = e["n"], e["groups"]
    scored = (e, f)
    active = sum(r["active"] for r in scored)
    sizes = sum(r["size_sum"] for r in scored)
    result = dict(task=first["task"], model=first["model"], eligible=e["eligible"],
                  n=n, n_test=first["n_test"], groups=g, features=first["features"],
                  fraction90=sizes/(2*n*g), count90=sizes/(2*n), zero_rows=2*n-active,
                  active_fraction90=_ratio(sizes-(2*n-active)*g, active*g),
                  max_error=max(r["error"] for r in scored))
    own = first["model"] in OWN
    if own:
        result.update(group_error=max(r["group_error"] for r in scored),
                      exact_fraction90=sum(r["exact_size"] for r in scored)/(2*n*g))
    if not e["eligible"]:
        return result
    hits, signed, full, complete_hits = agreement(_top(e), _top(f))
    result.update(top3=hits/(3*n), signed_top3=signed/(3*n), full_pairs=full,
                  full_top3=_ratio(complete_hits, 3*full),
                  half_top3=sum(r["half_hits"] for r in scored)/(6*n),
                  mask_win=sum(r["mask_points"] for r in scored)/(256*n),
                  mask_change=np.mean([r["mask_change"] for r in scored]),
                  random_change=np.mean([r["random_change"] for r in scored]))
    if own:
        valid = [r for r in scored if r["exact_mass"] > a.EPS]
        result.update(exact_top3=agreement(_top(e, "exact_top"), _top(f, "exact_top"))[0]/(3*n),
                      exact_agree=sum(agreement(_top(r), _top(r, "exact_top"))[0]
                                      for r in scored)/(6*n),
                      exact_mask_win=sum(r["exact_points"] for r in scored)/(256*n),
                      l1_fits=len(valid))
        for field in ("permutation", "column"):
            result[field+"_l1"] = _ratio(sum(r[field+"_gap"]/r["exact_mass"] for r in valid),
                                         len(valid))
    return result


def bounds(table):
    panel = table[table.eligible]
    n = panel.task.nunique()
    if n < 2 or set(panel.model) != set(MODELS) or len(panel) != len(MODELS)*n:
        raise ValueError("Incomplete primary panel")
    results = []
    for metric, sign in HARM.items():
        pivot = panel.pivot(index="task", columns="model", values=metric)
        if not np.isfinite(pivot).all().all():
            raise ValueError("Missing or non-finite task score")
        for competitor in MODELS[1:]:
            family, m = ("libraries", 9) if competitor in LIBS else ("internal", 3)
            critical = t.ppf(1-.05/m, n-1)
            harm = sign*(pivot["tail"]-pivot[competitor])
            upper = harm.mean() + critical*harm.std(ddof=1)/np.sqrt(n)
            checks = {f"pass_{p}pp": bool(upper < p/100) for p in (0, 1, 2, 3, 5)}
            results.append(dict(family=family, metric=metric, competitor=competitor,
                                tasks=n, critical=critical, harm=harm.mean(), upper=upper,
                                better=int((harm < -a.EPS).sum()), worse=int((harm > a.EPS).sum()),
                                worst=harm.idxmax(), worst_harm=harm.max(), **checks))
    frame = pd.DataFrame(results)
    frame["family_pass"] = frame.groupby("family").pass_3pp.transform("all")
    return frame


def tables(rows, registry):
    needed = {(task, seed, name) for task in registry for seed in SEEDS for name in MODELS}
    index, checks = {}, []
    for row in rows:
        key = (row["task"], row["seed"], row["model"])
        if key not in needed or key in index:
            raise ValueError(f"Unexpected fit {key}")
        meta = registry[key[0]]
        validate(row, meta)
        index[key] = row
        if key[2] in OWN:
            for unit, check in sorted(row["explain"]["oracle"].items()):
                checks.append(dict(task=key[0], seed=key[1], model=key[2], eligible=meta["eligible"],
                                   unit=unit, checked="error" in check, **check))
    if index.keys() != needed:
        raise ValueError("Missing fits")
    per_task = [pair(*(index[task, seed, name] for seed in SEEDS))
                for task in sorted(registry) for name in MODELS]
    frame = pd.DataFrame(per_task)
    agg = {k: "max" if k.endswith("error") else "mean" for k in frame
           if k not in ("task", "model", "eligible", "groups", "features", "n", "n_test")}
    summary = frame[frame.eligible].groupby("model", as_index=False).agg(agg)
    coalitions = pd.DataFrame(checks).sort_values(["task", "seed", "model", "unit"])
    return dict(tasks=frame, summary=summary, effects=bounds(frame), coalitions=coalitions)


def encode(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)+"\n").encode()


def prepared(task, categorical):
    from research.holdout100 import bench

    meta, inputs, _ = bench.prepare(task, SEEDS[0], categorical)
    x, y, test, _, tr, val, groups, _ = inputs
    data = {k: meta[k] for k in ("data_hash", "groups_hash", "features", "n_test", "n_train")}
    splits = {SEEDS[0]: (tr, val), SEEDS[1]: split(x, y, SEEDS[1])}
    data.update(profile(x, y, test, design(task, x, test, groups)), categorical=categorical,
                splits={str(s): source.digest(*indices) for s, indices in splits.items()})
    return data, (x, y, test, groups, splits)


def freeze():
    from research.holdout100 import bench

    config, prior = bench.locked(training=True)
    if (ARCHIVE.exists() or (ROOT / "protocol.json").exists() or any(CACHE.glob("*.json"))
            or (PRIOR / "runs.jsonl.gz").exists() or any(PRIOR.glob("*.part"))):
        raise FileExistsError("Freeze 101 after locking 100 and before starting either trial")
    registry = {}
    for task in config["tasks"]:
        registry[task] = prepared(task, task in config["categorical_tasks"])[0]
    included = [task for task in registry if registry[task]["eligible"]]
    if len(included) < 2:
        raise ValueError("Need at least two eligible tasks")
    registration = dict(prior=prior, registry=registry, seeds=SEEDS, models=MODELS,
                        run=bench.previous._source_hash(Path(__file__)),
                        plan=bench.previous._source_hash(Path(__file__).with_name("plan.md")))
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / "protocol.json").open("xb") as file:
        file.write(encode(registration))
    print(f"Frozen {len(included)} primary tasks from {len(registry)} tasks")
    print("Descriptive only:", sorted(set(registry)-set(included)))


def locked(training):
    from research.holdout100 import bench

    config, prior = bench.locked(training)
    blob = (ROOT / "protocol.json").read_bytes()
    protocol = json.loads(blob)
    registry = protocol["registry"]
    if (protocol["prior"] != prior or set(registry) != set(config["tasks"])
            or protocol["models"] != list(MODELS) or protocol["seeds"] != list(SEEDS)
            or protocol["run"] != bench.previous._source_hash(Path(__file__))
            or protocol["plan"] != bench.previous._source_hash(Path(__file__).with_name("plan.md"))):
        raise ValueError("Changed source or protocol")
    for meta in registry.values():
        if (meta["eligible"] != (meta["n_test"] >= 32 and meta["groups"] >= 4)
                or meta["n"] != min(a.N_TEST, meta["n_test"])):
            raise ValueError("Changed eligibility")
    return registry, sha256(blob).hexdigest(), prior


def first_rows(prior):
    checks = json.loads((PRIOR / "checksums.json").read_bytes())
    path = PRIOR / "runs.jsonl.gz"
    if sha256(path.read_bytes()).hexdigest() != checks[path.name] or prior != checks["protocol.json"]:
        raise ValueError("Changed 100 archive")
    fields = ("task", "seed", "model", "data_hash", "groups_hash", "features", "n_train",
              "n_test", "split_hash", "raw_hash", "rounds", "weights", "evaluated",
              "curves_hash", "explain")
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as file:
        for row in map(json.loads, file):
            if row["seed"] != SEEDS[0] or row["model"] not in MODELS:
                continue
            if row["protocol"] != prior:
                raise ValueError("Different 100 protocol")
            keep = {key: row[key] for key in fields}
            if row["model"] == "tail":
                keep.update({k: row[k] for k in ("tail_hash", "gap", "iterations")})
            rows.append(keep)
    return rows


def fit_task(task, meta, seeds, stamp, replay):
    from research.holdout100 import bench

    rows, inputs = [], None
    for seed in seeds:
        for name in MODELS:
            path = CACHE / (sha256(encode([stamp, task, seed, name])).hexdigest()+".json")
            if path.exists() and not replay:
                row = json.loads(path.read_bytes())
                if (row["task"], row["seed"], row["model"]) != (task, seed, name):
                    raise ValueError("Unexpected cached fit")
            else:
                if inputs is None:
                    check, inputs = prepared(task, meta["categorical"])
                    if check != meta:
                        raise ValueError(f"{task}: split or design changed")
                x, y, test, groups, splits = inputs
                tr, val = splits[seed]
                model, info = bench.fit(name, x, y, tr, val, seed)
                scores = collect(task, seed, name, model, x, y, test, groups)
                raw_hash = source.digest(a._predict(model.decision_function, test))
                del model
                common = {k: meta[k] for k in ("data_hash", "groups_hash", "features",
                                               "n_train", "n_test")}
                row = dict(task=task, seed=seed, model=name, **common, **info,
                           split_hash=source.digest(tr, val), raw_hash=raw_hash, explain=scores)
                if not replay:
                    tmp = path.with_suffix(".tmp")
                    tmp.write_bytes(encode(row))
                    tmp.replace(path)
            validate(row, meta)
            rows.append(row)
    return rows


def build(registry, stamp, workers, replay=False):
    if not replay:
        CACHE.mkdir(parents=True, exist_ok=True)
    jobs = sorted(registry, key=lambda task: -registry[task]["n_train"]*registry[task]["features"])
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        work = [pool.submit(fit_task, task, registry[task], SEEDS if replay else SEEDS[1:],
                            stamp, replay) for task in jobs]
        for i, done in enumerate(as_completed(work), 1):
            part = done.result()
            print(i, "/", len(work), part[0]["task"], flush=True)
            rows.extend(part)
    if locked(True)[1] != stamp:
        raise ValueError("Sources changed during training")
    return sorted(rows, key=lambda r: (r["task"], r["seed"], r["model"]))


def checksums():
    return {f: sha256((ROOT / f).read_bytes()).hexdigest()
            for f in ("protocol.json", ARCHIVE.name, *(name+".csv" for name in TABLES))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("freeze", "second", "build", "replay"):
        mode.add_argument("--"+flag, action="store_true")
    parser.add_argument("--workers", type=int, default=6, choices=range(1, 17))
    args = parser.parse_args()
    if args.freeze:
        freeze()
        return
    registry, stamp, prior = locked(args.build or args.second or args.replay)
    manifest = ROOT / "checksums.json"
    if (args.build or args.second) and (ARCHIVE.exists() or manifest.exists()):
        raise FileExistsError("Use --replay to verify a finished experiment")
    if args.second:
        build(registry, stamp, args.workers)
        return
    first = first_rows(prior)
    if args.build:
        second = build(registry, stamp, args.workers)
    else:
        if checksums() != json.loads(manifest.read_bytes()):
            raise ValueError("Changed 101 results")
        with gzip.open(ARCHIVE, "rt", encoding="utf-8") as file:
            second = list(map(json.loads, file))
    if any(row["seed"] != SEEDS[1] for row in second):
        raise ValueError("Wrong refit seed")
    results = tables(first+second, registry)
    if args.replay:
        saved = sorted(first+second, key=lambda r: (r["task"], r["seed"], r["model"]))
        actual = build(registry, stamp, args.workers, replay=True)
        for row, expected in zip(actual, saved, strict=True):
            if row != expected:
                raise ValueError(f"Different {row['task']}/{row['seed']}/{row['model']}")
        print(f"All {len(actual)} refits reproduced the archived data.")
    if args.build:
        ARCHIVE.write_bytes(gzip.compress(b"".join(map(encode, second)), mtime=0))
    for key in TABLES:
        payload = results[key].to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        path = ROOT / (key+".csv")
        if args.build:
            path.write_bytes(payload)
        elif payload != path.read_bytes():
            raise ValueError(f"Recalculation mismatch for {key}")
    if args.build:
        manifest.write_bytes(encode(checksums()))
    print(results["summary"].round(6).to_string(index=False))
    print(results["effects"].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
