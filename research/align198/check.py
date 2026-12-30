"""Audit 198 and 199 from archived runs with the Python standard library.

The records permit independent aggregation and exact matching of the off arm.
They contain digests, not individual predictions or attribution vectors, so
reconstructing per-fit scores from raw rows still requires model replay.
"""
from itertools import product
from math import exp, isfinite, log, log1p, sqrt
from pathlib import Path
import re
from statistics import mean, stdev
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.confirm143.check_bench import LIBS, _csv, _sha
from research.confirm143.check_scale import _protocol
from research.joint115.verify import archive, close, require, student


OLD = ("five", "four", "shift", "additive", "null")
NEW = ("varying", "mixed", "main")
CONTROL = ("shared", "random", *LIBS)
ARMS = ("off", "coarse", "refine")
FRESH = ("refine", "shared", "coarse", *LIBS)
METRICS = ("risk", "error")
FIELDS = ("risk", "bayes", "excess", "observed", "cpu", "error", "off", "noise", "zero")
EXACT = ("exact", "exact_off", "approximation")
PLAN = "f79a8330af6487bac6a1e7a7f1a993114b80fb0e686b678cd151b6f0699a0aee"


def _registry():
    # 199 links 198, which pins both the 197 plan and its full input journal.
    require(_sha(199) == PLAN, "199 protocol changed")
    old, mid, new = (_protocol(tag) for tag in (197, 198, 199))
    lock = _protocol(193)
    require(lock["profile"] == "shared" and lock["controls"] == list(LIBS)
            and [i for i, rule in enumerate(lock["rules"]) if rule["fraction"]] == [1, 5]
            and all(lock["rules"][i]["period"] == 4 for i in (1, 5)), "193 screen schedule")
    require([old[k] for k in ("width", "n", "valid", "test", "rows", "refs", "pairs")]
            == [24, 5120, 1024, 4096, 32, 4, 8], "197 design")
    for p, cases, first, models in ((old, OLD, 197011, CONTROL), (mid, OLD, 197011, ARMS),
                                    (new, NEW, 199011, FRESH)):
        require(p["order"] == list(cases) and p["models"] == list(models) and p["cap"] == 128
                and p["seeds"] == list(range(first, first+16)), (first, "design"))
    return old["seeds"], new["seeds"]


def _entropy(case, bayes):
    """Conditional entropy is even in the logit. Two laws have only two magnitudes."""
    def h(a):
        return log1p(exp(-a)) + a/(1+exp(a))

    if case in ("four", "shift"):
        close(bayes, h(1.5))
    elif case in ("five", "varying"):
        count = 4096*(bayes-h(2.75))/(h(.25)-h(2.75))
        require(0 <= count <= 4096 and abs(count-round(count)) < 1e-8, (case, "Bayes mixture"))
    elif case in ("main", "additive"):
        require(h(3.) <= bayes <= h(0.), (case, "Bayes support"))
    elif case == "mixed":
        require(h(4.1) <= bayes <= h(.2), (case, "Bayes support"))
    else:
        close(bayes, h(0.))


def _validate(r, key):
    case, seed, model = key
    require(key == (r["case"], r["seed"], r["model"]), (key, "run order"))
    for name in ("data", "game", "phi", "pred"):
        require(re.fullmatch("[0-9a-f]{64}", r[name]), (key, name))
    require(len(r["weights"]) == len(r["rounds"]) == 6 and
            all(type(n) is int and 1 <= n <= 128 for n in r["rounds"]) and
            all(0 <= w <= 1 for w in r["weights"]), (key, "six paths"))
    close(sum(r["weights"]), 1.)
    stages = ["search"]*6 + ["refit"]*6 if model == "catboost" else []
    require(r["stages"] == stages, (key, "stages"))
    require(("aligned" in r) == (model in ARMS), (key, "alignment field"))
    if model in ARMS:
        for i, (n, used) in enumerate(zip(r["rounds"], r["aligned"], strict=True)):
            cap = (n+3)//4 if i in (1, 5) and model != "off" else 0
            require(type(used) is int and 0 <= used <= cap, (key, i, "alignment count"))
    own = model not in LIBS
    require(all((k in r) == own for k in EXACT), (key, "exact scores"))
    for k in FIELDS + (EXACT if own else ()):
        require(isfinite(r[k]) and r[k] >= 0, (key, k))
    close(r["risk"]-r["bayes"], r["excess"])
    _entropy(case, r["bayes"])
    require(0 < r["bayes"] <= log(2.)+1e-12 and r["off"] <= r["error"]+1e-12,
            (key, "entropy or attribution"))
    if own:
        # L1 distances between the goal, the exact game and the permutation estimate.
        require(r["exact_off"] <= r["exact"]+1e-12 and
                abs(r["error"]-r["exact"]) <= r["approximation"]+1e-12 and
                abs(r["off"]-r["exact_off"]) <= r["approximation"]+1e-12 and
                r["approximation"] <= r["error"]+r["exact"]+1e-12, (key, "triangle"))
    if case in ("main", "additive", "null"):
        close(r["noise"], 0.)
    if case == "null":
        close(r["zero"], 0.)
        close(r["off"], r["error"])
        if own:
            close(r["exact_off"], r["exact"])


def _records(tag, cases, seeds, models):
    data = {}
    rows = archive(tag, len(cases)*len(seeds)*len(models))
    for (s, t, m), r in zip(product(seeds, cases, models), rows, strict=True):
        _validate(r, (t, s, m))
        data[t, s, m] = r
    return data


def _tables(tag, data, cases, seeds, models):
    require(set(data) == set(product(cases, seeds, models)), (tag, "incomplete grid"))
    for t in cases:
        require(len({data[t, s, models[0]]["data"] for s in seeds}) == 16,
                (tag, t, "duplicated samples"))
    for t, s in product(cases, seeds):
        for k in ("game", "data", "noise", "zero", "bayes"):
            require(len({data[t, s, m][k] for m in models}) == 1, (tag, t, s, k, "pairing"))
    means = []
    for t, m in product(cases, models):
        batch = [data[t, s, m] for s in seeds]
        summary = dict(case=t, model=m)
        for k in FIELDS+EXACT:
            summary[k] = mean(r[k] for r in batch) if k in batch[0] else None
        if tag != 197:
            summary["modified"] = mean(sum(r["aligned"]) for r in batch) if m in ARMS else None
        means.append(summary)
    _csv(tag, "means", "case model", means)

    effects = []
    critical = student(len(seeds)-1, 1-.05/(2*8))
    for t, metric, rival in product(cases, METRICS, models[1:]):
        d = [data[t, s, models[0]][metric]-data[t, s, rival][metric] for s in seeds]
        center, width = mean(d), critical*stdev(d)/sqrt(len(d))
        effects.append(dict(case=t, metric=metric, rival=rival, delta=center,
                            low=center-width, high=center+width,
                            wins=sum(v < -1e-12 for v in d), losses=sum(v > 1e-12 for v in d)))
    _csv(tag, "effects", "case metric rival", effects)
    print(f"{tag} verified {len(means)} averages and {len(effects)} paired contrasts.")
    return effects


def _historical(seeds):
    baseline = _records(197, OLD, seeds, CONTROL)
    _tables(197, baseline, OLD, seeds, CONTROL)
    runs = _records(198, OLD, seeds, ARMS)
    combined = baseline.copy()
    for (t, s, m), r in runs.items():
        if m == "off":
            reference = baseline[t, s, "shared"]
            original = {k: v for k, v in reference.items() if k not in ("cpu", "model")}
            repeat = {k: v for k, v in r.items() if k not in ("cpu", "model", "aligned")}
            require(original == repeat, (t, s, "off differs from shared"))
        else:
            combined[t, s, m] = r
    print("198 confirmed all 80 off controls against shared, retaining 197 CPU values.")
    _tables(198, combined, OLD, seeds, ("refine", *CONTROL, "coarse"))


def verify():
    old, fresh = _registry()
    _historical(old)
    data = _records(199, NEW, fresh, FRESH)
    effects = _tables(199, data, NEW, fresh, FRESH)
    # The other 22 contrasts are descriptive, including both varying/coarse rows.
    primary = {(r["metric"], r["rival"]): r["high"] for r in effects
               if r["case"] == "varying" and r["rival"] != "coarse"}
    require(set(primary) == set(product(METRICS, ("shared", *LIBS))), "199 primary comparisons")
    passed = sum(v < 0 for v in primary.values())
    print(f"199 varying has {passed}/8 negative upper bounds. "
          f"Largest upper bound {max(primary.values()):.10g}. Joint gate {passed == 8}.")


if __name__ == "__main__":
    verify()
