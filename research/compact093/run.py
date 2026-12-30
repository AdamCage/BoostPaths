"""093. Repeat 087 with six paths and 18 simultaneous upper harm bounds."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
import time

from research.compact087 import run as old, report
from boostpaths import compact_six
from boostpaths.pathcontrast import path_weights
import numpy as np
import pandas as pd
from scipy.stats import t


ROOT = Path("results/093")
ARCHIVE = ROOT / "runs.jsonl.gz"
CHECKSUM = "8f48de986d3080cdea4ddc9c4b2ea1b81106ff83f9f672e5a86489440d16fd68"
MODEL = "compact_six"
CONTROLS = (*old.METHODS, "compact")


def version():
    h = sha256((CHECKSUM + old.version()).encode())
    for path in (Path(__file__), Path(__file__).with_name("plan.md"), Path(compact_six.__file__)):
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def controls():
    base, archive, expected = old.controls()
    raw = gzip.decompress(old.ARCHIVE.read_bytes())
    if sha256(raw).hexdigest() != CHECKSUM:
        raise ValueError("Changed 087 archive")
    rows = list(map(json.loads, raw.splitlines()))
    prior = report.tables(rows, base, archive, expected, old.version())
    index = report.index_records(rows, expected, old.version())
    return base, archive, expected, prior["tasks"], index


def measure(task, seed, expected, signature):
    (x, y, test, yt, d), common = old.inputs(task)
    tr, val = old.source.inner_split(x, seed)
    meta = dict(common, seed=seed, inner_hash=old.source.digest(tr, val))
    report.match(meta, expected)
    cpu, wall = time.process_time(), time.perf_counter()
    model = compact_six.CompactBoostSix(random_state=seed).fit(x, y, validation_indices=val)
    fit_cpu, fit_wall = time.process_time()-cpu, time.perf_counter()-wall
    terms = [s.challenger for p in model.estimators_ for s in p.steps_ if s.challenger is not None]
    if any(c.kind == "state" or c.state != 0 or len(c.columns) > 4 for c in terms):
        raise ValueError("Unexpected recurrent or wide correction")
    depth = max(len(s.tree.columns) for p in model.estimators_ for s in p.steps_)
    lengths, weights = path_weights(model.validation_curves_[:2], len(val))
    np.testing.assert_array_equal(lengths, model.rounds_[:2])
    pair_logits = sum(w*p.decision_function(test)
                      for w, p in zip(weights, model.estimators_[:2], strict=True))
    attrs = old.explain(model, x, test, d)
    logits = model.decision_function(test)
    return dict(**meta, model=MODEL, version=signature, fit_cpu=fit_cpu, fit_wall=fit_wall,
                rounds=model.rounds_.tolist(), weights=model.weights_.tolist(), max_depth=depth,
                pair_hash=old.source.digest(pair_logits), pair_weights=weights.tolist(),
                counts=Counter(c.kind for c in terms), max_columns=max((len(c.columns) for c in terms), default=0),
                test_logits=logits.tolist(), test_scores=report.scores(yt, logits), **attrs)


def verify_pairs(rows, controls):
    seen = set()
    for row in rows:
        key = row["task"], row["seed"]
        if key in seen or key not in controls or row["model"] != MODEL:
            raise ValueError("Unexpected six-path fit")
        seen.add(key)
        prior = controls[key]
        if (len(row["rounds"]) != 6 or not 1 <= row["max_depth"] <= 8
                or row["pair_weights"] != prior["weights"] or row["rounds"][:2] != prior["rounds"]
                or row["pair_hash"] != old.source.digest(np.array(prior["test_logits"]))
                or any(row[k] != prior[k] for k in ("hashes", "n_test", "sample_y"))):
            raise ValueError(f"Inconsistent two-path control {key}")
    if seen != controls.keys():
        raise ValueError("Incomplete six-path panel")


def bounds(table):
    n = table.task.nunique()
    if n < 2 or set(table.model) != {MODEL, *CONTROLS} or len(table) != 7*n:
        raise ValueError("Incomplete panel")
    critical = t.ppf(1 - .05/18, n-1)
    # The 087 correction is descriptive and applies only to its five original controls.
    subset = table[table.model != "compact"].replace({"model": {MODEL: "compact"}})
    previous = report.harm_bounds(subset).set_index(["metric", "competitor"])
    results = []
    for metric, sign in report.HARM.items():
        pivot = table.pivot(index="task", columns="model", values=metric)
        if not np.isfinite(pivot).all().all():
            raise ValueError("Invalid task score")
        for name in CONTROLS:
            d = sign * (pivot[MODEL] - pivot[name])
            upper = d.mean() + critical*d.std(ddof=1)/np.sqrt(n)
            eligible = table[table.model.isin([MODEL, name])]
            complete = n == 20
            if metric in ("fraction90", "top3"):
                field = "active90" if metric == "fraction90" else "top3_rows"
                complete &= bool((eligible[field] == old.a.N_TEST).all())
            checks = {f"pass_{p}pp": complete and upper < p/100 for p in (0, 1, 2, 3, 5)}
            extra = {}
            if name in old.METHODS:
                other = previous.loc[(metric, name), :]
                extra = dict(upper15=other.upper, pass15_3pp=other.pass_3pp)
            results.append(dict(metric=metric, competitor=name, tasks=n, complete=complete,
                                harm=d.mean(), upper=upper, critical=critical,
                                worse=int((d > old.a.EPS).sum()), better=int((d < -old.a.EPS).sum()),
                                worst=d.idxmax(), worst_harm=d.max(), **checks, **extra))
    return pd.DataFrame(results)


def coalitions(rows):
    result = []
    for row in rows:
        for game, check in row["oracle"].items():
            error = np.nan
            if "exact" in check:
                error = np.abs(np.array(check["exact"]) - check["estimate"]).max()
            result.append(dict(task=row["task"], seed=row["seed"], game=game,
                               changed=check["changed"], max_depth=row["max_depth"], error=error))
    return pd.DataFrame(result)


def tables(rows, baseline, archive, expected, prior, index, signature):
    verify_pairs(rows, index)
    # Reuse the 087 validators and aggregation without changing the saved model tag.
    converted = [dict(r, model="compact") for r in rows]
    six = report.tables(converted, baseline, archive, expected, signature)["tasks"]
    new = six[six.model == "compact"].assign(model=MODEL)
    frame = pd.concat([prior, new], ignore_index=True).sort_values(["task", "model"])
    agg = {k: "max" if k.endswith("error") else "mean"
           for k in frame if k not in ("model", "task", "width", "n_train", "groups")}
    summary = frame.groupby("model", as_index=False).agg(agg)
    return dict(tasks=frame, summary=summary, effects=bounds(frame), coalitions=coalitions(rows))


def warm():
    x = np.random.default_rng(42).normal(size=(80, 8))
    m = compact_six.CompactBoostSix(n_estimators=5).fit(x, (x[:, 0] > 0).astype(int))
    m.explain(x[:3], reference=x[5])


def build(expected, signature, workers):
    warm()
    heavy = ["adult", "taiwan", "magic", "phishing", "shoppers", "pulsar"]
    order = heavy + [t for t in old.TASKS if t not in heavy]
    with ProcessPoolExecutor(workers, initializer=warm) as pool:
        jobs = [pool.submit(measure, t, s, expected[t, s], signature) for t in order for s in old.SEEDS]
        rows = [f.result() for f in jobs]
    if signature != version():
        raise ValueError("Changed model or protocol")
    return sorted(rows, key=lambda r: (r["task"], r["seed"]))


def checksums():
    return {f: sha256((ROOT / f).read_bytes()).hexdigest() for f in (
        "runs.jsonl.gz", "tasks.csv", "summary.csv", "effects.csv", "coalitions.csv")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--repeat", "--replay", action="store_true")
    mode.add_argument("--inputs", action="store_true")
    parser.add_argument("--workers", type=int, default=5, choices=range(1, 11))
    args = parser.parse_args()
    baseline, archive, expected, prior, index = controls()
    signature = version()
    manifest = ROOT / "checksums.json"
    if args.build:
        if manifest.exists() or ARCHIVE.exists():
            raise FileExistsError("Use --repeat to reproduce a completed run")
        rows = build(expected, signature, args.workers)
    else:
        if json.loads(manifest.read_bytes()) != checksums():
            raise ValueError("Changed result files")
        with gzip.open(ARCHIVE, "rt", encoding="utf-8") as file:
            rows = list(map(json.loads, file))
    results = tables(rows, baseline, archive, expected, prior, index, signature)
    if args.inputs or args.repeat:
        saved = {(r["task"], r["seed"]): r for r in rows}
        old.verify_inputs(expected, saved)
        if args.repeat:
            old.repeat_check(build(expected, signature, args.workers), saved)
    if args.build:
        ROOT.mkdir(parents=True, exist_ok=True)
        data = "".join(json.dumps(r, sort_keys=True, allow_nan=False, separators=(",", ":"))+"\n"
                       for r in rows)
        ARCHIVE.write_bytes(gzip.compress(data.encode(), compresslevel=5, mtime=0))
    report.save_or_check(results, ROOT, args.build)
    if args.build:
        manifest.write_bytes((json.dumps(checksums(), sort_keys=True, indent=2)+"\n").encode())


if __name__ == "__main__":
    main()
