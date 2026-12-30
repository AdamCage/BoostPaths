"""095. Match six paths per library to the 093 archived six-path explanations."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
from hashlib import sha256
import json
from pathlib import Path
import time

from research.compact093 import run as six
from research.compact087 import run as old, report
from research.explain079 import attribution as a
from research.search083 import run as wide
import numpy as np
import pandas as pd
from scipy.stats import t


ROOT = Path("results/095")
ARCHIVE = ROOT / "runs.jsonl.gz"
CHECKSUM = "5bcb6f5726863988c5adec913cd7520ceedb024091cf760785f948f119f37919"
LIBS = old.source.BASELINES
KEY = ("task", "seed", "model")


def version():
    h = sha256((CHECKSUM + six.version()).encode())
    for path in (Path(__file__), Path(__file__).with_name("plan.md"), Path(wide.__file__)):
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def digest(f, base, halves, changes):
    return old.source.digest(*(np.asarray(x, dtype=np.float64) for x in (f, base, halves, changes)))


def controls():
    raw = gzip.decompress(six.ARCHIVE.read_bytes())
    if sha256(raw).hexdigest() != CHECKSUM:
        raise ValueError("Changed six-path reference")
    compact = list(map(json.loads, raw.splitlines()))
    source = six.controls()
    table = six.tables(compact, *source, six.version())["tasks"]
    lookup = {(r["task"], r["seed"]): r for r in compact}
    expected = {}
    for r in source[1]:
        if r["model"] not in LIBS:
            continue
        key = tuple(r[k] for k in KEY)
        archived = lookup[key[:2]]
        expected[key] = dict(data_hash=r["data_hash"], inner_hash=r["inner_hash"],
                             full_hash=archived["full_hash"], sample_y=archived["sample_y"],
                             n_train=r["n_train"], n_test=archived["n_test"], groups=r["groups"],
                             width=r["width"], order=r["fit_cpu"], weights=r["weights"],
                             rounds=r["rounds"], pair_hash=digest(r["f"], r["base"],
                                                                  r["halves"], r["changes"]))
    if len(expected) != 120:
        raise ValueError("Incomplete controls")
    return table[table.model.isin([*LIBS, six.MODEL])], expected


def explain(predict, x, sample, design):
    f, base, halves = a.contributions(predict, sample, x, design)
    changes = a.deletion(predict, f, sample, x, design, halves.mean(axis=1))
    return f, base, halves, changes


def validate(row, expected, signature):
    if (row["version"] != signature or row["rounds"][:2] != expected["rounds"]
            or row["prior_weights"] != expected["weights"]
            or any(row[k] != expected[k] for k in ("pair_hash", "data_hash", "inner_hash",
                   "full_hash", "sample_y", "n_train", "n_test", "groups", "width"))):
        raise ValueError("Mismatched design or two-path attribution")
    if (any(len(row[k]) != 6 for k in ("rounds", "weights", "evaluated"))
            or not all(1 <= n <= m <= 768 for n, m in zip(row["rounds"], row["evaluated"]))
            or not np.isclose(sum(row["weights"]), 1., atol=1e-10, rtol=0)
            or min(row["weights"]) < 0 or not 0 <= row["test_scores"][0] < np.inf
            or not 0 <= row["test_scores"][1] <= 1):
        raise ValueError("Invalid six-path model")
    report.prior.summarize(row)
    full = report.prior._array(row, "test_logits", (row["n_test"],))
    np.testing.assert_array_equal(full[:a.N_TEST], row["f"])


def measure(key, expected, signature):
    task, seed, name = key
    (x, y, test, yt, d), common = old.inputs(task)
    tr, val = old.source.inner_split(x, seed)
    meta = dict(common, model=name, seed=seed, inner_hash=old.source.digest(tr, val))
    report.match(meta, expected)
    sample = test[:a.N_TEST]
    c0, w0 = time.process_time(), time.perf_counter()
    predict, details = wide.candidate(name, x, y, tr, val, seed)
    c1, w1 = time.process_time(), time.perf_counter()

    def six_logits(points):
        return predict(points)[1]

    f, base, halves = a.contributions(six_logits, sample, x, d)
    c2, w2 = time.process_time(), time.perf_counter()
    changes = a.deletion(six_logits, f, sample, x, d, halves.mean(axis=1))
    c3, w3 = time.process_time(), time.perf_counter()
    pair = explain(lambda points: predict(points)[0], x, sample, d)
    logits = six_logits(test)
    row = dict(**meta, **details, version=signature, pair_hash=digest(*pair), f=f.tolist(),
               base=base.tolist(), halves=halves.tolist(), changes=changes.tolist(),
               fit_cpu=c1-c0, fit_wall=w1-w0, common_cpu=c2-c1, common_wall=w2-w1,
               mask_cpu=c3-c2, mask_wall=w3-w2, test_logits=logits.tolist(),
               test_scores=report.scores(yt, logits))
    validate(row, expected, signature)
    return row


def bounds(table):
    n = table.task.nunique()
    if n < 2 or set(table.model) != {six.MODEL, *LIBS} or len(table) != 4*n:
        raise ValueError("Incomplete four-model panel")
    critical = t.ppf(1 - .05/9, n-1)
    results = []
    for metric, sign in report.HARM.items():
        pivot = table.pivot(index="task", columns="model", values=metric)
        if not np.isfinite(pivot).all().all():
            raise ValueError("Missing or invalid scores")
        for name in LIBS:
            d = sign*(pivot[six.MODEL]-pivot[name])
            upper = d.mean() + critical*d.std(ddof=1)/np.sqrt(n)
            complete = n == 20
            if metric in ("fraction90", "top3"):
                field = "active90" if metric == "fraction90" else "top3_rows"
                eligible = table[table.model.isin([six.MODEL, name])]
                complete &= bool((eligible[field] == a.N_TEST).all())
            checks = {f"pass_{p}pp": complete and upper < p/100 for p in (0, 1, 2, 3, 5)}
            results.append(dict(metric=metric, competitor=name, tasks=n, complete=complete,
                                harm=d.mean(), upper=upper, critical=critical,
                                worse=int((d > a.EPS).sum()), better=int((d < -a.EPS).sum()),
                                worst=d.idxmax(), worst_harm=d.max(), **checks))
    return pd.DataFrame(results)


def aggregate(first, second):
    stats, phi = [], []
    for row in (first, second):
        result, values = report.prior.summarize(row)
        loss, brier = report.scores(row["sample_y"], row["f"])
        result.update(loss32=loss, brier32=brier, full_logloss=row["test_scores"][0],
                      full_brier=row["test_scores"][1])
        stats.append(result)
        phi.append(values)
    overlap, signed, count = a.stability(*phi)
    out = {k: first[k] for k in ("task", "model", "n_train", "width", "groups")}
    out.update(top3=overlap, signed_top3=signed, top3_rows=count)
    for key in stats[0]:
        agg = max if key.endswith("error") else np.mean
        out[key] = agg([s[key] for s in stats])
    return out


def tables(rows, baseline, expected, signature):
    index = {}
    for row in rows:
        key = tuple(row[k] for k in KEY)
        if key in index or key not in expected:
            raise ValueError("Unexpected or duplicate run")
        validate(row, expected[key], signature)
        index[key] = row
    if index.keys() != expected.keys():
        raise ValueError("Missing control runs")
    records = [aggregate(*(index[task, seed, name] for seed in old.SEEDS))
               for task in old.TASKS for name in LIBS]
    libs = pd.DataFrame(records)
    compact = baseline[baseline.model == six.MODEL][libs.columns]
    frame = pd.concat([libs, compact], ignore_index=True).sort_values(["task", "model"])
    agg = {k: "max" if k.endswith("error") else "mean"
           for k in frame if k not in ("model", "task", "width", "n_train", "groups")}
    summary = frame.groupby("model", as_index=False).agg(agg)
    return dict(tasks=frame, summary=summary, effects=bounds(frame), reference=bounds(baseline))


def build(expected, signature, workers):
    order = sorted(expected, key=lambda k: -expected[k]["order"])
    with ProcessPoolExecutor(workers) as pool:
        jobs = [pool.submit(measure, k, expected[k], signature) for k in order]
        for i, done in enumerate(as_completed(jobs), start=1):
            done.result()
            if i % 10 == 0:
                print(i, "/", len(jobs), flush=True)
        rows = [job.result() for job in jobs]
    if version() != signature:
        raise ValueError("Sources changed during training")
    return rows


def repeat(rows, saved):
    def numbers(r):
        return {k: v for k, v in r.items() if not k.endswith(("_cpu", "_wall"))}
    for r, ref in zip(rows, saved, strict=True):
        if numbers(r) != numbers(ref):
            raise ValueError(f"Different refit for {tuple(r[k] for k in KEY)}")
    print(f"Exactly reproduced {len(rows)} fits and attribution experiments, excluding timings.")


def checksums():
    return {f: sha256((ROOT / f).read_bytes()).hexdigest() for f in (
        "runs.jsonl.gz", "tasks.csv", "summary.csv", "effects.csv", "reference.csv")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--replay", action="store_true")
    parser.add_argument("--workers", type=int, default=12, choices=range(1, 13))
    args = parser.parse_args()
    baseline, expected = controls()
    signature = version()
    manifest = ROOT / "checksums.json"
    if args.build:
        if manifest.exists() or ARCHIVE.exists():
            raise FileExistsError("Use --replay to verify the existing run")
        rows = build(expected, signature, args.workers)
    else:
        if json.loads(manifest.read_bytes()) != checksums():
            raise ValueError("Changed results")
        with gzip.open(ARCHIVE, "rt", encoding="utf-8") as file:
            rows = list(map(json.loads, file))
    results = tables(rows, baseline, expected, signature)
    if args.replay:
        repeat(build(expected, signature, args.workers), rows)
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
