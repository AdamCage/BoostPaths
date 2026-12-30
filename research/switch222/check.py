"""Audit 222 and its twelve primary comparisons with Python -BS.

The archive has per-path lengths and initial losses, hashes for the complete
fit and summaries of the holdout contrast. Recomputing the underlying rows,
individual leaf values or nearest physical cut transfers needs a full replay.
"""
from itertools import product
from math import isfinite, log, sqrt
from pathlib import Path
from statistics import mean, stdev
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.conditional219 import check as old
from research.confirm143.check_bench import LIBS, _csv, _sha
from research.confirm143.check_scale import _protocol
from research.duo157.verify import weights
from research.joint115.verify import archive, close, require, student
from research.suite169.check import _hashes


CASES = ("silent", "visible", "axis")
SEEDS = tuple(range(222011, 222027))
NEW = ("switch", "marginal", "axis")
PRIMARY = ("marginal", "axis", "scaled", *LIBS)
MODELS = ("switch", *PRIMARY, "hybrid")
EXTRA = {"info", "original", "index", "kept", "passed", "found", "weight"}
FIELDS = ("risk", "observed", "error", "bayes", "noise", "exact", "off",
          "kept", "passed", "found", "weight", "cpu")

# Generator-only fixture, independent of the model fits and their answers.
# In increasing SEEDS order, for each case as indexed in conditional219.run.CASES:
# np.random.default_rng([219, seed, case_index]).permutation(24)[:6]
# Only these first six field IDs are needed to verify the recorded found flag.
COLUMNS = {
    "visible": (
        (14, 4, 13, 1, 12, 5), (19, 15, 14, 6, 18, 3), (1, 21, 6, 19, 14, 9), (19, 20, 9, 16, 23, 10),
        (21, 16, 17, 4, 6, 10), (0, 18, 5, 15, 11, 1), (9, 4, 5, 17, 8, 13), (10, 12, 21, 13, 2, 11),
        (0, 20, 18, 1, 3, 13), (21, 8, 7, 13, 20, 17), (21, 20, 13, 2, 3, 9), (1, 8, 3, 4, 2, 11),
        (23, 2, 7, 16, 3, 8), (1, 8, 10, 0, 17, 15), (10, 21, 1, 9, 20, 7), (20, 18, 21, 2, 15, 9),
    ),
    "silent": (
        (10, 9, 16, 11, 19, 12), (2, 23, 10, 9, 17, 4), (20, 12, 1, 7, 19, 5), (13, 19, 16, 21, 22, 8),
        (9, 1, 11, 14, 6, 7), (11, 22, 13, 16, 2, 4), (5, 21, 17, 14, 0, 1), (23, 14, 7, 0, 3, 8),
        (18, 5, 10, 22, 15, 12), (5, 0, 16, 14, 15, 21), (2, 19, 13, 8, 5, 17), (2, 15, 18, 14, 9, 22),
        (0, 4, 11, 7, 22, 21), (1, 2, 17, 16, 14, 4), (13, 1, 7, 3, 4, 18), (0, 14, 4, 5, 7, 1),
    ),
    "axis": (
        (9, 15, 14, 2, 17, 18), (14, 18, 17, 11, 22, 0), (0, 16, 2, 13, 10, 9), (18, 5, 4, 15, 21, 3),
        (0, 1, 23, 14, 7, 16), (10, 4, 13, 0, 7, 20), (13, 3, 12, 15, 22, 17), (18, 22, 21, 19, 4, 15),
        (0, 18, 20, 2, 16, 9), (4, 13, 14, 22, 9, 18), (3, 2, 14, 7, 19, 9), (18, 5, 8, 12, 23, 13),
        (19, 16, 10, 4, 5, 3), (6, 5, 2, 7, 23, 9), (18, 20, 3, 14, 23, 12), (7, 1, 21, 2, 10, 14),
    ),
}


def _settings():
    old._settings()
    require(_sha(222) == "28a7c35c3b77129b9dd6fe0238802a6e49c938b6146a0f4fc5eacc4c9044904f",
            "222 frozen protocol")
    cfg, ref = _protocol(222), _protocol(219)
    require(tuple(cfg["order"]) == CASES and cfg["primary"] == "silent"
            and tuple(cfg["seeds"]) == SEEDS and not set(SEEDS).intersection(old.SEEDS)
            and tuple(cfg["models"]) == MODELS and tuple(cfg["comparisons"]) == PRIMARY
            and all(cfg[k] == ref[k] for k in ("metrics", "cap", "n", "test", "valid", "width")),
            "222 cases, seeds, fit budgets and comparisons")
    for case in CASES:
        old._games(case)
        require(len(COLUMNS[case]) == len(SEEDS) and all(len(set(v)) == 6 and
                0 <= min(v) <= max(v) < 24 for v in COLUMNS[case]), "222 generator fixture")


def _rule(rule, key):
    """Check that the two experts and the 1–4 selector fields are disjoint."""
    require(set(rule) == {"left", "right", "orientation", "columns", "cuts"}, (key, "rule"))
    columns, cuts = rule["columns"], rule["cuts"]
    require(len(columns) == len(cuts) and 1 <= len(columns) <= (1 if key[-1] == "axis" else 4),
            (key, "selector order"))
    left, right = rule["left"], rule["right"]
    for part in (left, right):
        require(set(part) == {"column", "cut", "direction"}, (key, "expert"))
    ids = [*columns, left["column"], right["column"]]
    require(len(ids) == len(set(ids)) and all(type(v) is int and 0 <= v < 24 for v in ids)
            and all(type(v) is int and 1 <= v < 96 for v in (*cuts, left["cut"], right["cut"]))
            and all(type(v) is int and abs(v) == 1 for v in
                    (rule["orientation"], left["direction"], right["direction"])),
            (key, "switch fields, orientations or cut positions"))
    return (tuple(ids), rule["orientation"], left["direction"], right["direction"])


def _gate(r, key):
    t, s, _ = key
    info = r["info"]
    flags = {"proposal", "selected", "passed"}
    proposal = info["proposal"]
    require(type(info["passed"]) is type(info["selected"]) is bool and
            all(type(r[k]) is int and r[k] in (0, 1) for k in ("passed", "kept", "found")),
            (key, "flags"))
    found = passed = selected = False
    if proposal is not None:
        ids = _rule(proposal, key)[0]
        truth = COLUMNS[t][s-SEEDS[0]]
        found = (set(ids[:-2]) == set(truth[:1 if t == "axis" else 4])
                 and set(ids[-2:]) == set(truth[4:]))
        flags.update(("loss", "threshold", "disagree", "norm", "statistic"))
        n, norm, stat = info["disagree"], info["norm"], info["statistic"]
        # For signs centered within each disagreement stratum the sum of
        # absolute centered signs is also their sum of squares.
        require(type(n) is int and 0 <= n <= 1024 and 0 <= norm <= n+1e-10
                and abs(stat) <= norm+1e-10 and 0 <= info["loss"] <= log(4098),
                (key, "disagreement contrast or validation loss"))
        critical = sqrt(2*norm*log(100.))
        close(info["threshold"], critical)
        passed = norm > 0 and stat > critical
        if passed:
            flags.add("refit")
            require(_rule(info["refit"], key) == _rule(proposal, key), (key, "transferred rule"))
            selected = info["loss"] + 1/1024 < min(r["original"])
    require(set(info) == flags and info["selected"] == r["kept"] == selected
            and info["passed"] == r["passed"] == passed and r["found"] == found,
            (key, "support, directional gate or one-nat improvement"))
    return selected


def _fit(r, key, base):
    require(EXTRA <= r.keys(), (key, "switch diagnostics"))
    # New rows store the exact support flag instead of the four tree
    # continuation counters in the old control schema.
    core = {k: v for k, v in r.items() if k not in EXTRA}
    require(core.keys() == base.keys()-set(old.BRANCH)
            and (r["case"], r["seed"], r["model"]) == key and r["stages"] == [],
            (key, "switch schema or order"))
    _hashes(r, " ".join(old.DIGESTS), key)
    require(all(type(r[k]) in (float, int) and 0 <= r[k] < float("inf") for k in old.FIELDS + old.EXACT)
            and all(type(n) is int and 1 <= n <= 128 for n in r["rounds"])
            and all(0 <= w <= 1 for w in r["weights"]) and abs(sum(r["weights"])-1) <= 1e-12,
            (key, "switch scores and weights"))
    close(r["excess"], r["risk"]-r["bayes"])
    err, exact, approx = r["error"], r["exact"], r["approximation"]
    require(r["off"] <= err+1e-12 and r["exact_off"] <= exact+1e-12
            and abs(err-exact) <= approx+1e-12 and approx <= err+exact+1e-12
            and abs(r["off"]-r["exact_off"]) <= approx+1e-12, (key, "attribution triangle"))
    original = r["original"]
    require(len(original) == 6 and all(0 <= v and isfinite(v) for v in original), (key, "path losses"))
    losses = list(original)
    rounds = list(base["rounds"])
    if _gate(r, key):
        j = original.index(max(original))
        require(type(r["index"]) is int and r["index"] == j and r["weight"] == r["weights"][j],
                (key, "worst trajectory or replacement weight"))
        rounds[j], losses[j] = 1, r["info"]["loss"]
    else:
        require(r["index"] is None and r["weight"] == 0 and
                all(core[k] == base[k] for k in core.keys()-{"cpu", "model"}),
                (key, "fallback changed the scaled fit"))
    require(r["rounds"] == rounds, (key, "altered path length"))
    for v, w in zip(r["weights"], weights(losses, 1.5/1024), strict=True):
        close(v, w)


def _records():
    rows = {}
    for (s, t, m), r in zip(product(SEEDS, CASES, MODELS), archive(222, 384), strict=True):
        key = t, s, m
        if m not in NEW:
            old._fit(r, key)
        rows[key] = r
    for field in ("data", "game"):
        require(len({v[field] for v in rows.values()}) == 48, (222, field, "distinct designs"))
    for t, s in product(CASES, SEEDS):
        matched = {m: rows[t, s, m] for m in MODELS}
        base = matched["scaled"]
        old._truth(base, (t, s, "scaled"))
        for k in ("game", "data", "bayes", "noise", "zero"):
            require(all(r[k] == base[k] for r in matched.values()), (t, s, k, "paired design"))
        original = matched["switch"]["original"]
        experts = []
        for m in NEW:
            r = matched[m]
            _fit(r, (t, s, m), base)
            require(r["original"] == original, (t, s, m, "changed original path losses"))
            rule = r["info"]["proposal"]
            if rule is not None:
                experts.append((rule["left"], rule["right"], r["info"]["disagree"]))
        require(not experts or all(v == experts[0] for v in experts), (t, s, "different experts"))
        for v, w in zip(base["weights"], weights(original, 1.5/1024), strict=True):
            close(v, w)
        require(all(matched["hybrid"]["rounds"][i] == base["rounds"][i] for i in (0, 2, 3, 4)),
                (t, s, "hybrid common paths"))
    return rows


def check222():
    _settings()
    rows = _records()
    averages = []
    for case, model in product(CASES, MODELS):
        fits = [rows[case, s, model] for s in SEEDS]
        # For scaled and hybrid, found is the inherited tree count, not
        # a support hit rate. It does not enter the twelve primary tests.
        averages.append(dict(case=case, model=model, **{
            k: mean(r[k] for r in fits) if k in fits[0] else None for k in FIELDS}))
    _csv(222, "means", "case model", averages)

    # Rebuild the entire CSV, but decide only on silent and the six
    # registered rivals, with a two-sided Bonferroni family of size 12.
    critical = student(15, 1-.025/12)
    effects, upper = [], {}
    for case, metric, rival in product(CASES, old.METRICS, MODELS[1:]):
        d = [rows[case, s, "switch"][metric]-rows[case, s, rival][metric] for s in SEEDS]
        center, width = mean(d), critical*stdev(d)/sqrt(len(d))
        effects.append(dict(case=case, metric=metric, rival=rival, delta=center,
                            low=center-width, high=center+width,
                            wins=sum(v < -1e-12 for v in d), losses=sum(v > 1e-12 for v in d)))
        if case == "silent" and rival in PRIMARY:
            upper[metric, rival] = center+width
    _csv(222, "effects", "case metric rival", effects)
    require(set(upper) == set(product(old.METRICS, PRIMARY)) and len(upper) == 12, "222 comparisons")
    count = sum(x < 0 for x in upper.values())
    print("222 verified 384 fits, 48 games, 24 means and 42 contrasts.")
    print(f"222 silent has {count}/12 negative primary upper bounds. "
          f"Largest upper bound {max(upper.values()):.10g}. Joint gate {count == 12}.")


if __name__ == "__main__":
    check222()
