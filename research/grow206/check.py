"""Independent arithmetic checks of 206 from its journal and the earlier sweep totals.

Only the journal and CSV files are read. Training arrays, the original pseudorandom
streams and the winning-search property are outside this standard-library audit.
"""
import csv
from itertools import product
import json
from math import exp, fsum, isclose, isfinite, log1p, sqrt
from pathlib import Path
import re


RESULTS = Path(__file__).resolve().parents[2] / "results"
CASES = ("median", "quarter", "eighth", "mixed", "random", "main", "weak", "null")
SIZES = (512, 2048, 8192)
POLICIES = {"median4": 70, "anchors4": 210, "grow1": 8, "seedall": 162, "growall": 162}
FITS = tuple(product(POLICIES, (1, 2)))
REPS = 128


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _sweep():
    # Selected successes are exactly the intersection of correct supports
    # with supplied-support successes, because their tie streams coincide.
    keys = ("support", "selected_one", "selected_two", "supplied_one", "supplied_two")
    with (RESULTS / "205/sweep.csv").open(newline="", encoding="ascii") as f:
        rows = csv.DictReader(f, strict=True)
        for (case, n), row in zip(product(CASES[:3], SIZES), rows, strict=True):
            require((row["case"], int(row["n"]), int(row["reps"])) == (case, n, REPS),
                    "Unexpected 201 sweep cell")
            counts = {k: int(row[k+"_count"]) for k in keys}
            for k, count in counts.items():
                require(0 <= count <= REPS and float(row[k+"_rate"]) == count / REPS,
                        f"201 sweep rate {case} {n} {k}")
            for passes in ("one", "two"):
                a, b = counts["support"], counts["supplied_"+passes]
                require(max(0, a+b-REPS) <= counts["selected_"+passes] <= min(a, b),
                        f"201 sweep intersection {case} {n} {passes}")


def _cuts(pairs):
    require(all(type(j) is int and type(k) is int and 0 <= j < 8 and 1 <= k <= 7
                for j, k in pairs) and len(dict(pairs)) == len(pairs), "Invalid sign")
    return dict(pairs)


def _distribution(actual, found):
    """Convolve the 2-by-2 sign law over the eight elementary bins of each field."""
    counts = {(1, 1): 1}
    for j in actual.keys() | found.keys():
        a, b = actual.get(j, 0), found.get(j, 0)
        pairs = ((-1, -1, min(a, b)), (-1, 1, max(a-b, 0)),
                 (1, -1, max(b-a, 0)), (1, 1, 8-max(a, b)))
        new = {}
        for (u, v), count in counts.items():
            for t, s, freq in pairs:
                if freq:
                    key = u*t, v*s
                    new[key] = new.get(key, 0) + count*freq
        counts = new
    size = 8**len(actual.keys() | found.keys())
    require(sum(counts.values()) == size, "Incomplete joint mass")
    return [(t, s, count/size) for (t, s), count in counts.items()]


def _loss(z, p):
    return p*log1p(exp(-z)) + (1-p)*log1p(exp(z))


def _population(truth, fitted, b, alpha, beta, intercept):
    # Average the two binary losses conditional on the true and fitted signs.
    law = _distribution(truth, fitted)
    et = fsum(t*w for t, _, w in law)
    es = fsum(s*w for _, s, w in law)
    cov = fsum((s-es)*(t-et)*w for t, s, w in law)
    gain = (b*cov)**2/(.01 + .25*(1-es*es))
    ref = (b*(1-et*et))**2/(.01 + .25*(1-et*et))
    risk = fsum(w*_loss(alpha+beta*s, .5+b*t) for t, s, w in law)
    const = _loss(intercept, .5+b*et)
    require(0 <= gain <= ref + 1e-14, "Score above oracle")
    return gain, ref, risk, const


def _training(n, intercept, alpha, beta, gain):
    """Recover the integer training contingency table implied by the fitted step."""
    require(all(isfinite(z) for z in (intercept, alpha, beta, gain)), "Nonfinite fit")
    positives = n*(.5+intercept/4)
    require(positives.is_integer() and 0 <= positives <= n, "Invalid class count")
    if beta == 0:
        require(alpha == intercept and gain == 0, "Inconsistent zero coefficient")
        return
    mean = (intercept-alpha)/beta
    plus = round(n*(1+mean)/2)
    require(0 <= plus <= n, "Invalid sign count")
    mu = 2*plus/n - 1
    den = .01 + .25*(1-mu**2)
    joint = round(plus*positives/n + n*beta*den/2)
    require(max(0, plus+positives-n) <= joint <= min(plus, positives), "Infeasible counts")
    cov = 2*(joint/n - plus*positives/n**2)
    require(abs(beta-cov/den) < 1e-13 and abs(alpha+beta*mu-intercept) < 1e-13
            and abs(gain-cov*cov/den) < 1e-14, "Inconsistent training score")


def _measure(r, truth, method, k):
    fit = r["fits"][f"{method}_{k}"]
    start, add, final = (_cuts(fit[name]) for name in ("start", "added", "cuts"))
    d, q, real = len(start), len(final), len(truth)
    grow = method in ("grow1", "growall")
    require(1 <= d <= q <= 4 and d+len(add) == q and start.keys() | add.keys() == final.keys()
            and list(final) == sorted(final) and list(start) == sorted(start)
            and (grow or not add), "Invalid growth sequence")
    require((method not in ("median4", "anchors4") or d == 4)
            and (method != "grow1" or d == 1) and len(set(start.values())) == 1
            and set(start.values()) <= ({2, 4, 6} if method == "anchors4" else {4}),
            "Start outside the assigned search")
    checks = POLICIES[method] + 7*k*(d+q)*(q-d+1)//2
    if grow:
        checks += 7*sum(8-i for i in range(d, q+1) if i < 4)
    require(fit["checks"] == checks, "Wrong number of candidates")
    first = r["fits"][method+"_1"]
    require(fit["start"] == first["start"] and
            (grow or fit["train_gain"] >= first["train_gain"]), "Inconsistent sweep")
    if method == "growall":
        frozen = r["fits"][f"seedall_{k}"]
        require(fit["start"] == frozen["start"] and
                (fit["train_gain"] > frozen["train_gain"] if add else
                 all(fit[name] == frozen[name] for name in ("cuts", "alpha", "beta", "train_gain"))),
                "Growth from unmatched seed or without improvement")
    _training(r["n"], r["intercept"], fit["alpha"], fit["beta"], fit["train_gain"])
    gain, ref, risk, const = _population(truth, final, r["amplitude"], fit["alpha"],
                                         fit["beta"], r["intercept"])
    return dict(start_order=d, order=q, checks=checks, added=bool(add), over=q > real,
                missed=not (truth.keys() <= final.keys()) if real else None,
                support=truth.keys() == final.keys() if real else None,
                exact=truth == final if real else None, train_gain=fit["train_gain"],
                pop_gain=gain, oracle=ref, share=gain/ref if real else None,
                risk=risk, risk_constant=const, change=risk-const, worse=risk-const > 1e-12)


def _summary(group, method, k):
    rows = group[method, k]
    out = {}
    for key in rows[0]:
        out[key] = None if rows[0][key] is None else fsum(r[key] for r in rows)/REPS
        if key in ("added", "over", "exact", "support"):
            out[key+"_count"] = None if out[key] is None else sum(r[key] for r in rows)
    for i in range(1, 5):
        out[f"order_{i}"] = sum(r["order"] == i for r in rows)
    for label, base in (("median4", ("median4", k)), ("seedall", ("seedall", k)),
                        ("one", (method, 1))):
        for key in ("exact", "pop_gain", "risk"):
            name = key+"_vs_"+label
            if out[key] is None:
                out[name] = out[name+"_se"] = None
                continue
            delta = [a[key]-b[key] for a, b in zip(rows, group[base], strict=True)]
            avg = out[name] = fsum(delta)/REPS
            out[name+"_se"] = sqrt(fsum((v-avg)**2 for v in delta)/(REPS*(REPS-1)))
    return out


def _check_row(row, case, n, method, k, summary):
    ident = dict(case=case, n=str(n), method=method, passes=str(k), reps=str(REPS))
    require(row is not None and row.keys() == ident.keys() | summary.keys()
            and all(row[name] == val for name, val in ident.items()), f"Unexpected row {ident}")
    for key, value in summary.items():
        cell = row[key]
        good = cell == "" if value is None else isclose(float(cell), value, rel_tol=5.1e-12,
                                                        abs_tol=8e-16)
        require(good, f"{ident} {key} archived {cell!r}, recomputed {value!r}")


def check206():
    """Check all paired summaries, the logged design, and the 201 sweep supplement."""
    _sweep()
    hashes = set()
    allowed = {"median": [4]*4, "quarter": [2, 2, 6, 6], "eighth": [1, 1, 7, 7],
               "mixed": [1, 4, 4, 7], "main": [1], "weak": [1], "null": []}
    with (RESULTS/"206/simulation.jsonl").open(encoding="ascii") as source, (
        RESULTS/"206/simulation.csv"
    ).open(encoding="ascii", newline="") as table:
        summary = csv.DictReader(table, strict=True)
        require(len(summary.fieldnames) == len(set(summary.fieldnames)), "Duplicate header")
        for case, n in product(CASES, SIZES):
            group = {key: [] for key in FITS}
            for rep in range(REPS):
                r = json.loads(source.readline())
                require((r["case"], r["n"], r["rep"]) == (case, n, rep)
                        and set(r["fits"]) == {f"{m}_{k}" for m, k in FITS}
                        and re.fullmatch("[a-f0-9]{64}", r["hash"]) and r["hash"] not in hashes,
                        f"Invalid or duplicate trial {case} {n} {rep}")
                hashes.add(r["hash"])
                truth = _cuts(r["truth"])
                require((len(truth) == 4 if case == "random" else
                         sorted(truth.values()) == allowed[case])
                        and r["amplitude"] == {"weak": .08, "null": 0.}.get(case, .3),
                        "Incorrect target law")
                for m, k in FITS:
                    group[m, k].append(_measure(r, truth, m, k))
            for m, k in FITS:
                _check_row(next(summary, None), case, n, m, k, _summary(group, m, k))
        require(next(source, None) is None and next(summary, None) is None, "Trailing records")


if __name__ == "__main__":
    check206()
    print("206 verified: 3072 trials, 30720 fitted steps, 240 paired summaries. "
          "201 sweep supplement: 9 rows internally consistent.")
