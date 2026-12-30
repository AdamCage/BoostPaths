"""Study 206. One-sign search on synthetic laws with exact out-of-sample scoring."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
from io import StringIO
from itertools import combinations, product
import json
from math import isclose, prod, sqrt
import os
from pathlib import Path
from statistics import mean, stdev
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np

from research.seal201 import sweep


OUT = Path(__file__).resolve().parents[2]/"results/206"
SEED = 206011
REPS = 128
SIZES = (512, 2048, 8192)
CASES = (*sweep.CASES, "mixed", "random", "main", "weak", "null")
METHODS = ("median4", "anchors4", "grow1", "seedall", "growall")
PASSES = (1, 2)
SCANS = dict(median4=70, anchors4=210, grow1=8, seedall=162, growall=162)
STARTS = (2, 4, 6)
SUBSETS = tuple(s for d in range(1, 5) for s in combinations(range(8), d))
FOUR = SUBSETS[-70:]
PRODUCTS = np.array([sweep._PATTERN[:, s].prod(axis=1) for s in SUBSETS], dtype=float)


def key(case, n, rep):
    return [SEED, CASES.index(case), n, rep]


def sample(case, n, rep):
    """Fixed law per case, new independent supports and labels per repetition."""
    stream = key(case, n, rep)
    rng = np.random.default_rng([*stream, 0])
    cuts = np.random.default_rng([*stream, 1])
    if case in ("main", "weak", "null"):
        support = () if case == "null" else ((int(rng.integers(8)), 1),)
        amplitude = {"main": .3, "weak": .08, "null": 0.}[case]
        cells = (8*rng.random((8, n))).astype(np.int8)
        y = (rng.random(n) < .5 + amplitude*sign(cells, support)).astype(float)
        return cells, y, support, amplitude
    if case == "random":
        target = cuts.integers(1, 8, size=4)
    else:
        target = cuts.permutation((4, 4, 1, 7) if case == "mixed" else sweep.CASES[case])
    cells, y, selected = sweep.sample(n, target, rng)
    return cells, y, tuple(zip(selected.tolist(), target.tolist(), strict=True)), .3


def sign(cells, cuts):
    out = np.ones(cells.shape[1], dtype=np.int8)
    for j, k in cuts:
        out *= (cells[j] >= k)*2 - 1
    return out


def _scores(cells, y, anchor):
    # Tabulate the 256 possible rows once at each common starting threshold.
    patterns = sweep._BITS @ (cells >= anchor)
    counts = np.bincount(patterns, minlength=256)
    sums = np.bincount(patterns, weights=y, minlength=256)
    basis = PRODUCTS if anchor == 4 else PRODUCTS[-70:]
    return sweep.score(len(y), y.sum(), basis @ counts, basis @ sums)


def starts(cells, y, stream):
    grid = [_scores(cells, y, k) for k in STARTS]
    med = grid[1]

    def choose(values, offset):
        return sweep._winner(values, np.random.default_rng([*stream, 2, offset]))

    def point(cols, cut):
        return tuple((j, cut) for j in cols)

    block, idx = divmod(choose(np.concatenate([g[-70:] for g in grid]), 0), 70)
    best = point(SUBSETS[choose(med, 1)], 4)
    return dict(median4=point(FOUR[choose(med[-70:], 2)], 4), anchors4=point(FOUR[idx], STARTS[block]),
                grow1=point(SUBSETS[choose(med[:8], 3)], 4), seedall=best, growall=best)


def _gain(y, sy, s):
    return float(sweep.score(len(y), sy, s.sum(), (s*y).sum()))


def _sweep(cells, y, cuts, passes, rng):
    """Indices remain sorted even when the appended column precedes an old one."""
    sy = y.sum()
    s = sign(cells, cuts)
    fit = list(cuts)
    for _ in range(passes):
        for i, (j, current) in enumerate(fit):
            residual = s * (2*(cells[j] >= current) - 1)
            values = sweep._cut_scores(cells[j], residual, y, sy)
            k = 1 + sweep._winner(values, rng, current=current-1)
            fit[i] = (j, k)
            s = residual * (2*(cells[j] >= k) - 1)
    return tuple(fit), s


def _append(cells, y, fit, s, rng):
    """Exhaustively try every unused column and every one of its seven cuts."""
    sy = y.sum()
    used = {j for j, _ in fit}
    free = [j for j in range(8) if j not in used]
    values = np.concatenate([sweep._cut_scores(cells[j], s, y, sy) for j in free])
    if values.max() <= _gain(y, sy, s):
        return None
    i, k = divmod(sweep._winner(values, rng), 7)
    return free[i], 1+k


def fit(cells, y, start, method, passes, stream):
    """Only observed features, labels, a chosen start, search policy and tie stream enter here."""
    if method not in METHODS or passes not in PASSES or not 1 <= len(start) <= 4:
        raise ValueError("Invalid growth policy")
    cuts, additions, checks = start, [], SCANS[method]
    while True:
        rng = np.random.default_rng([*stream, 3, len(cuts)])
        cuts, s = _sweep(cells, y, cuts, passes, rng)
        checks += 7*passes*len(cuts)
        if len(cuts) == 4 or method not in ("grow1", "growall"):
            break
        checks += 7*(8-len(cuts))
        new = _append(cells, y, cuts, s, np.random.default_rng([*stream, 4, len(cuts)]))
        if new is None:
            break
        additions.append(new)
        cuts = tuple(sorted((*cuts, new)))
    average = float(s.mean())
    beta = (float((s*y).mean()) - float(y.mean())*average)/(sweep.H*(1-average**2) + sweep.RIDGE)
    alpha = float((y.mean()-.5)/sweep.H) - beta*average
    return dict(start=start, added=additions, cuts=cuts, checks=checks,
                train_gain=_gain(y, y.sum(), s), alpha=alpha, beta=beta)


def moments(truth, fitted):
    """E[T], E[S], E[T S] on fresh independent points. Cut zero represents a missing sign."""
    a, b = dict(truth), dict(fitted)
    et = prod(1-k/4 for k in a.values())
    es = prod(1-k/4 for k in b.values())
    ets = prod(1-abs(a.get(j, 0)-b.get(j, 0))/4 for j in sorted(a.keys() | b.keys()))
    return et, es, ets


def population(truth, amplitude, fitted, alpha, beta, intercept):
    """Exact population D of the selected sign and actual test risk of its fitted coefficients."""
    et, es, ets = moments(truth, fitted)
    gain = (amplitude*(ets-et*es))**2/(sweep.H*(1-es**2) + sweep.RIDGE)
    p = .5 + amplitude*et
    ps = .5*es + amplitude*ets
    softplus = .5*((1+es)*np.logaddexp(0., alpha+beta) + (1-es)*np.logaddexp(0., alpha-beta))
    risk = float(softplus-alpha*p-beta*ps)
    constant = float(np.logaddexp(0., intercept) - p*intercept)
    return float(gain), risk, constant


def trial(job):
    case, n, rep = job
    cells, y, truth, amplitude = sample(case, n, rep)
    stream = key(case, n, rep)
    seeds = starts(cells, y, stream)
    intercept = float((y.mean()-.5)/sweep.H)
    fits = {}
    for method, passes in product(METHODS, PASSES):
        fits[f"{method}_{passes}"] = fit(cells, y, seeds[method], method, passes, stream)
    digest = sha256(cells.tobytes() + y.astype(np.uint8).tobytes()).hexdigest()
    return dict(case=case, n=n, rep=rep, hash=digest, truth=truth, amplitude=amplitude,
                intercept=intercept, fits=fits)


def _assess(record, method, passes):
    a = record["fits"][f"{method}_{passes}"]
    initial = dict(a["start"])
    final = dict(a["cuts"])
    truth = dict(record["truth"])
    added = dict(a["added"])
    d0, d, real = len(initial), len(final), len(truth)
    if not (1 <= d0 <= d <= 4 and d == d0+len(a["added"]) == len(a["cuts"])
            and final.keys() == initial.keys() | added.keys()
            and list(final) == sorted(final) and all(0 <= j < 8 and 1 <= k <= 7 for j, k in final.items())):
        raise ValueError("Invalid search path")
    active = method in ("grow1", "growall")
    expected = SCANS[method] + 7*passes*sum(range(d0, d+1))
    if active:
        expected += 7*sum(8-i for i in range(d0, min(d+1, 4)))
    if expected != a["checks"] or (not active and d != d0):
        raise ValueError("Wrong number of scores")
    args = (record["amplitude"], a["cuts"], a["alpha"], a["beta"], record["intercept"])
    gain, risk, constant = population(record["truth"], *args)
    var = 1-prod(1-k/4 for k in truth.values())**2
    oracle = (record["amplitude"]*var)**2/(sweep.H*var+sweep.RIDGE)
    if not 0 <= gain <= oracle+1e-14 or (real and (truth == final) != isclose(gain, oracle, abs_tol=1e-14)):
        raise ValueError("Population gain violates the oracle bound")
    return dict(start_order=d0, order=d, checks=a["checks"], added=int(d > d0),
                over=int(d > real), missed=int(not truth.keys() <= final.keys()) if real else None,
                support=int(truth.keys() == final.keys()) if real else None,
                exact=int(truth == final) if real else None,
                train_gain=a["train_gain"], pop_gain=gain, oracle=oracle,
                share=gain/oracle if real else None, risk=risk, risk_constant=constant,
                change=risk-constant, worse=int(risk-constant > 1e-12))


def _paired(row, measures, base, label):
    for k in ("exact", "pop_gain", "risk"):
        name = f"{k}_vs_{label}"
        if measures[0][k] is None:
            row[name] = row[name+"_se"] = None
        else:
            d = [a[k]-b[k] for a, b in zip(measures, base, strict=True)]
            row[name] = mean(d)
            row[name+"_se"] = stdev(d)/sqrt(len(d))


def aggregate(data):
    ids = set()
    for case, n in product(CASES, SIZES):
        sets = {(m, k): [] for m, k in product(METHODS, PASSES)}
        for rep in range(REPS):
            record = next(data)
            if ((record["case"], record["n"], record["rep"]) != (case, n, rep)
                    or record["hash"] in ids or len(record["fits"]) != len(sets)):
                raise ValueError("Unpaired design")
            ids.add(record["hash"])
            for m, k in sets:
                sets[m, k].append(_assess(record, m, k))
                a = record["fits"][f"{m}_{k}"]
                b = record["fits"][f"{m}_1"]
                if a["start"] != b["start"] or (k == 2 and a["train_gain"] < b["train_gain"]-1e-12
                        and m not in ("growall", "grow1")):
                    raise ValueError("Unmatched starts or a downhill sweep")
                if m == "growall":
                    seed = record["fits"][f"seedall_{k}"]
                    if a["start"] != seed["start"] or a["train_gain"] < seed["train_gain"]-1e-12:
                        raise ValueError("Growth reduced the gain")
        for (m, k), values in sets.items():
            row = dict(case=case, n=n, method=m, passes=k, reps=len(values))
            for name in values[0]:
                v = [r[name] for r in values]
                row[name] = mean(v) if v[0] is not None else None
            for name in ("support", "exact", "added", "over"):
                row[name+"_count"] = sum(r[name] for r in values) if values[0][name] is not None else None
            for i in range(1, 5):
                row[f"order_{i}"] = sum(r["order"] == i for r in values)
            _paired(row, values, sets["median4", k], "median4")
            _paired(row, values, sets["seedall", k], "seedall")
            _paired(row, values, sets[m, 1], "one")
            yield row
    if next(data, None) is not None:
        raise ValueError("Unexpected trailing records")


def generate(workers):
    if not 1 <= workers <= 4:
        raise ValueError("Use one to four workers")
    jobs = product(CASES, SIZES, range(REPS))
    if workers == 1:
        yield from map(trial, jobs)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            yield from pool.map(trial, jobs, chunksize=4)


def render(workers):
    log = StringIO()

    def records():
        for r in generate(workers):
            log.write(json.dumps(r, separators=(",", ":"), allow_nan=False)+"\n")
            yield r

    rows = list(aggregate(records()))
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v for k, v in row.items()})
    return {"simulation.jsonl": log.getvalue().encode("ascii"), "simulation.csv": output.getvalue().encode("ascii")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true", help="write new results only")
    mode.add_argument("--check", action="store_true", help="recompute all trials (default)")
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 5))
    args = parser.parse_args()
    if args.build:
        OUT.mkdir(exist_ok=True, parents=True)
        if any((OUT/k).exists() for k in ("simulation.csv", "simulation.jsonl")):
            raise FileExistsError("Use --check for an existing run")
    for filename, body in render(args.workers).items():
        if args.build:
            with (OUT/filename).open("xb") as f:
                f.write(body)
        elif (OUT/filename).read_bytes() != body:
            raise ValueError(f"{filename} differs")
        print(filename, len(body.splitlines()), "rows", sha256(body).hexdigest())


if __name__ == "__main__":
    main()
