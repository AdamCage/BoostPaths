"""Independent arithmetic audit of the single-tree screens in 221 (Python -BS).

The archived aggregates allow integer feasibility checks for the validation
contrasts. Recreating predictions, selected bins, actual row allocations and
the true-probability risks from their hashes requires the separate replay.
"""
from hashlib import sha256
from itertools import product
from math import exp, isfinite, isqrt, log, sqrt
from pathlib import Path
import re
from statistics import mean
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.confirm143.check_bench import _sha
from research.confirm143.check_scale import _protocol, _table
from research.joint115.verify import archive, require


CASES = ("silent", "sum", "noise")
SEEDS = tuple(range(221011, 221139))
MODELS = ("switch", "marginal", "axis")
SCORES = ("pair", "found", "both", "error", "disagree", "passed", "risk", "guarded")
PLAN = "9be2b17d2d550d9036782eeb558fec61920e8f47fd3cf9f705cf01f3b9cd2133"
# Generator fixture computed independently of any fits or journal entries.
# sha256(bytes(int(v) for s in SEEDS for v in
#              np.random.default_rng([219, s, 1]).permutation(24)[:6])).hexdigest()
FIELDS = "f6f7e788f2d93ac6213f51c31e98e54fa5070c4ee46da224381b27b9622e0f75"


def _settings():
    require(_sha(221) == PLAN, "221 frozen protocol")
    plan, paired, old = map(_protocol, (221, 222, 219))
    require(tuple(plan["order"]) == CASES and tuple(plan["models"]) == MODELS
            and tuple(plan["seeds"]) == SEEDS and tuple(paired["models"][:3]) == MODELS
            and old["order"][1] == "silent", "221 search and generator profiles")
    for prev in (paired, old):
        require(not set(SEEDS).intersection(prev["seeds"])
                and (prev["n"], prev["valid"], prev["width"], prev["test"]) == (5120, 1024, 24, 4096),
                "221 design or seed overlap")


def _hash(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _rule(rule, fields, key):
    require(set(rule) == {"left", "right", "orientation", "columns", "cuts"}, (key, "rule"))
    experts = rule["left"], rule["right"]
    for part in experts:
        require(set(part) == {"column", "cut", "direction"}, (key, "expert"))
    cols, cuts = rule["columns"], rule["cuts"]
    require(len(cols) == len(cuts) and 1 <= len(cols) <= (1 if key[-1] == "axis" else 4),
            (key, "selector order"))
    pair = [e["column"] for e in experts]
    ids = pair + cols
    require(len(ids) == len(set(ids)) and all(type(i) is int and 0 <= i < 24 for i in ids)
            and all(type(i) is int and 1 <= i < 96 for i in cuts+[e["cut"] for e in experts])
            and all(type(i) is int and abs(i) == 1 for i in
                    [rule["orientation"], *[e["direction"] for e in experts]]), (key, "bins or signs"))
    return set(pair).intersection(fields[4:]), set(cols) == set(fields[:4])


def _labels(a, b, q, s):
    """Feasible positive-label totals for group sizes a,b and scaled norm and score.

    Let x,y count positive predicted signs d in the two groups, p,r the
    respective numbers of positive labels, and j the total number with
    d=+1 and Y=1. Then
       q = ab Q / 4 = b x(a-x) + a y(b-y)
       s = ab S / 4 = ab j - b x p - a y r.
    The second identity gives two modular constraints on p,r. The overlap
    interval for j is necessary and sufficient in the two binary tables.
    """
    for x in range(a+1):
        u, leftover = divmod(q - b*x*(a-x), a)
        if leftover or u < 0 or 4*u > b*b:
            continue
        root = isqrt(b*b - 4*u)
        for y in {(b-root)//2, (b+root)//2}:
            if y*(b-y) != u:
                continue
            ps = [p for p in range(a+1) if (s+b*x*p) % a == 0]
            rs = [r for r in range(b+1) if (s+a*y*r) % b == 0]
            for p, r in product(ps, rs):
                j, rem = divmod(s + b*x*p + a*y*r, a*b)
                if (rem == 0 and max(0, p+x-a) + max(0, r+y-b) <= j
                        <= min(p, x) + min(r, y)):
                    yield p, r


def _feasible(records):
    """All profiles share the two disagreement strata and their label totals."""
    n = records[0]["disagree"]
    if n < 2:
        return all(v[k] == 0 for v in records for k in ("norm", "statistic"))
    # One empty group is equivalent to one row with a zero centered weight
    # appended as the second group. Its label does not affect either sum.
    for size in range(n//2, -1, -1):
        a, b = max(size, 1), n-size
        z = a*b/4
        probe = records[0]["norm"]*z
        if abs(probe-round(probe)) > 1e-10*z:
            continue
        totals = [(v["norm"]*z, v["statistic"]*z) for v in records]
        if any(abs(x-round(x)) > 1e-10*z for pair in totals for x in pair):
            continue
        feasible = None
        for q, s in totals:
            possible = _labels(a, b, round(q), round(s))
            feasible = set(possible) if feasible is None else feasible.intersection(possible)
            if not feasible:
                break
        if feasible:
            return True
    return False


def _point(key, fields, r):
    case, seed, model = key
    require(set(r) == {*SCORES, "pred", "rule", "norm", "statistic", "threshold"}
            and _hash(r["pred"]), (key, "profile schema or prediction digest"))
    common, found = _rule(r["rule"], fields, key)
    pair = len(common) == 2
    flags = dict(pair=int(pair), found=int(found), both=int(pair and found))
    require(all(type(r[k]) is int and v == r[k] for k, v in flags.items()), (key, "support flags"))
    n, q, s = r["disagree"], r["norm"], r["statistic"]
    numeric = ("norm", "statistic", "threshold", "error", "risk", "guarded")
    require(all(type(r[k]) is float and isfinite(r[k]) for k in numeric)
            and type(n) is int and 0 <= n <= 1024 and 0 <= q <= n+1e-10 and abs(s) <= q+1e-10,
            (key, "centered signs or validation count"))
    threshold = sqrt(2*log(100.)*q)
    passed = q > 0 and s > threshold
    require(abs(r["threshold"]-threshold) <= 1e-12 and r["passed"] is passed,
            (key, "one-sided validation decision"))
    error, risk = r["error"], r["risk"]
    require(0 <= error <= 1 and (error*4096).is_integer() and (common or error == 1),
            (key, "expert choice count"))
    # Each conditional truth is 1/2 or sigmoid(+/-1.4). The smoothed leaf
    # probability lies in [1/4098, 4097/4098] with 4096 training rows.
    p = 1/(1+exp(-1.4))
    lower = log(2.) if case == "noise" else -p*log(p)-(1-p)*log(1-p)
    guarded = risk if passed else log(2.)
    require(lower-1e-12 <= risk <= log(4098) and abs(r["guarded"]-guarded) <= 1e-14,
            (key, "risk or logit-zero fallback"))
    return dict(case=case, model=model, seed=seed, **flags, error=error, disagree=n,
                passed=passed, risk=risk, guarded=guarded)


def _records():
    designs, digests, points = {}, set(), []
    jobs = product(SEEDS, CASES)
    for (s, t), row in zip(jobs, archive(221, 384), strict=True):
        key = t, s
        require(set(row) == {"case", "seed", "inputs", "data", "fields", "records"}
                and type(row["seed"]) is int and (row["case"], row["seed"]) == key, (key, "job"))
        fields, records = row["fields"], row["records"]
        require(set(records) == set(MODELS) and len(fields) == len(set(fields)) == 6
                and all(type(i) is int and 0 <= i < 24 for i in fields)
                and _hash(row["inputs"]) and _hash(row["data"]), (key, "design"))
        design = row["inputs"], fields
        require(designs.setdefault(s, design) == design, (key, "unpaired matrices or truth"))
        digests.add(row["data"])
        profiles = [records[m] for m in MODELS]
        for m, r in zip(MODELS, profiles, strict=True):
            points.append(_point((t, s, m), fields, r))
        first = profiles[0]
        require(all(r["disagree"] == first["disagree"] and
                    all(r["rule"][k] == first["rule"][k] for k in ("left", "right"))
                    for r in profiles), (key, "different expert screens"))
        require(_feasible(profiles), (key, "inconsistent validation counts, norms or scores"))
    require(len(digests) == 384 and len({d[0] for d in designs.values()}) == 128,
            "221 duplicate draws or label designs")
    ordered = bytes(i for s in SEEDS for i in designs[s][1])
    require(sha256(ordered).hexdigest() == FIELDS, "221 generator fields")
    return points


def check221():
    _settings()
    points = _records()
    _table(221, "tasks", "case model seed", points)
    means = []
    for case, model in product(CASES, MODELS):
        subset = [r for r in points if r["case"] == case and r["model"] == model]
        require(len(subset) == 128, (case, model, "replicates"))
        means.append(dict(case=case, model=model, **{k: mean(r[k] for r in subset) for k in SCORES}))
    _table(221, "means", "case model", means)
    print("221 verified 384 paired designs, 1152 screens, 9 profile means.")
    for row in means:
        print(f'{row["case"]} {row["model"]}   both {128*row["both"]:.0f}/128   '
              f'passed {128*row["passed"]:.0f}/128   choice error {row["error"]:.6f}')


if __name__ == "__main__":
    check221()
