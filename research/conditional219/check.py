"""Standard-library audit of the registered conditional routing experiment.

The law and its six-sign reference game can be checked exactly. The journal
contains hashes and summary counts. Reconstructing the particular sampled
rows, predictions, trees or attribution vectors requires a full replay.
"""
from itertools import product
from math import comb, exp, isfinite, log1p, sqrt
from pathlib import Path
import re
from statistics import mean, stdev
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.align198.check import EXACT, FIELDS, METRICS
from research.confirm143.check_bench import LIBS, _csv, _sha
from research.confirm143.check_scale import _protocol
from research.joint115.verify import archive, close, require, student


PLAN = "7e34fb7b06edac1247f5310e37176040db5d00d2a597c185224b0f7da2c445b7"
CASES = ("visible", "silent", "axis")
SEEDS = tuple(range(219012, 219028))
PRIMARY = ("axis_only", *LIBS)
MODELS = ("scaled", *PRIMARY, "aligned", "projected", "hybrid")
BRANCH = ("linked", "below", "found", "joint")
DIGESTS = ("data", "game", "phi", "pred")


def _settings():
    require(_sha(219) == PLAN, "219 protocol changed")
    p, base = _protocol(219), _protocol(197)
    require(tuple(p["order"]) == CASES and tuple(p["seeds"]) == SEEDS and 219011 not in SEEDS
            and tuple(p["models"]) == MODELS and p["primary"] == "visible"
            and tuple(p["comparisons"]) == PRIMARY and tuple(p["metrics"]) == METRICS,
            "219 cases, pilot exclusion or comparisons")
    for cfg in (p, base):
        require((cfg["n"], cfg["valid"], cfg["width"], cfg["test"], cfg["cap"])
                == (5120, 1024, 24, 4096, 128), "219 data and compute budgets")
    require((base["rows"], base["refs"], base["pairs"]) == (32, 4, 8),
            "219 reference and permutation design")
    earlier, transfer, paths = _protocol(207), _protocol(218), _protocol(212)["paths"]
    require(not set(earlier["seeds"]).intersection(SEEDS) and earlier["cap"] == 128
            and {"scaled", "projected", "aligned"} <= set(transfer["models"]),
            "219 controls")
    for model in ("scaled", "aligned"):
        spec = paths[model]
        require(spec["strength"] is None and [r["slot"] for r in spec["recipes"]] == list(range(6))
                and [i for i, r in enumerate(spec["recipes"]) if r["scale"]]
                == ([1, 5] if model == "scaled" else []), (219, model, "profile"))


def _games(case):
    """Check all 64 x 64 endpoint pairs in integer tenths of a logit.

    The remaining 18 columns are dummies. A parity term allocates its total
    change equally among sign changes. Compare this to the unrestricted
    six-player coalition formula, including unchanged signs and axis dummies.
    """
    regime_mask = 1 if case == "axis" else 15
    terms = [(7, 16), (7, 32), (7, regime_mask | 16), (-7, regime_mask | 32)]
    if case != "silent":
        terms.append((15, regime_mask))
    signs = range(64)
    oracle = []
    for row in signs:
        regime = (-1)**(row & regime_mask).bit_count()
        selected = 16 if regime > 0 else 32
        value = (15*regime if case != "silent" else 0) + (-14 if row & selected else 14)
        oracle.append(value)
        require(value == sum(a*(-1)**(row & mask).bit_count() for a, mask in terms),
                (219, case, "regime expansion"))
    require({abs(v) for v in oracle} == ({14} if case == "silent" else {1, 29}),
            (219, case, "logit support"))
    # Sixty times the Shapley weights 1 / (6 choose(5,k)) are integers.
    bits = (1, 2, 4, 8, 16, 32)
    edges = [[(s, s | bit, 60//(6*comb(5, s.bit_count()))) for s in signs if not s & bit]
             for bit in bits]
    for ref, row in product(signs, repeat=2):
        change = ref ^ row
        values = [oracle[ref ^ (s & change)] for s in signs]
        expected = [0]*6
        for amplitude, mask in terms:
            flips = mask & change
            count = flips.bit_count()
            if count % 2:
                share = 120*amplitude*(-1)**(row & mask).bit_count()//count
                for j, bit in enumerate(bits):
                    if flips & bit:
                        expected[j] += share
        direct = [sum(w*(values[v]-values[u]) for u, v, w in edges_j) for edges_j in edges]
        require(direct == expected and sum(direct) == 60*(oracle[row]-oracle[ref]),
                (219, case, ref, row, "truth game"))


def _truth(row, key):
    case, _, _ = key

    def entropy(magnitude):
        return log1p(exp(-magnitude)) + magnitude/(1.+exp(magnitude))

    # The silent response always has magnitude 1.4. In the other two cases
    # every test row contributes one of exactly two conditional entropies.
    if case == "silent":
        close(row["bayes"], entropy(1.4))
    else:
        lo, hi = entropy(2.9), entropy(.1)
        n = 4096*(row["bayes"]-lo)/(hi-lo)
        require(0 <= n <= 4096 and abs(n-round(n)) < 1e-8, (219, key, "Bayes mixture"))
    # A nonzero term changes by 3 or 7/5, split between 1, 3 or 5 sign
    # changes. The exact mean norm is on a rational grid. For the permutation
    # error include the 16 paths per reference. Reversal is exact for degree <=2.
    for field, den in (("zero", 75), ("noise", 1200)):
        v = row[field]*32*4*den
        require(abs(v-round(v)) < 1e-7, (219, key, "truth grid", field))
    require(row["zero"] <= (5.6 if case == "silent" else 8.6)+1e-12,
            (219, key, "truth magnitude"))
    if case == "axis":
        require(row["noise"] < 1e-12, (219, key, "antithetic pairs"))


def _fit(row, key):
    _, _, model = key
    own = model not in LIBS
    scalar = FIELDS + (EXACT if own else ())
    schema = {"case", "seed", "model", "rounds", "weights", "stages", *DIGESTS, *scalar}
    if own:
        schema.update(BRANCH)
    require(row.keys() == schema and type(row["seed"]) is int
            and (row["case"], row["seed"], row["model"]) == key, (219, key, "schema/order"))
    require(all(re.fullmatch("[0-9a-f]{64}", row[k]) for k in DIGESTS), (219, key, "hashes"))
    stages = ["search"]*6+["refit"]*6 if model == "catboost" else []
    rounds, weights = row["rounds"], row["weights"]
    require(len(rounds) == len(weights) == 6 and all(type(n) is int and 1 <= n <= 128 for n in rounds)
            and all(0 <= w <= 1 for w in weights) and abs(sum(weights)-1.) <= 1e-12
            and row["stages"] == stages, (219, key, "fit budget or stages"))
    require(all(type(row[k]) in (int, float) and isfinite(row[k]) and row[k] >= 0. for k in scalar)
            and row["off"] <= row["error"]+1e-12, (219, key, "scores"))
    close(row["excess"], row["risk"]-row["bayes"])
    if own:
        # Only the three multivariate trajectories can contain a composite node.
        linked, below, found, joint = (row[k] for k in BRANCH)
        require(all(type(row[k]) is int for k in BRANCH)
                and 0 <= linked <= below <= found <= joint <= sum(rounds[1::2])
                and (model != "axis_only" or joint == 0), (219, key, "continuation counts"))
        err, exact, approx = row["error"], row["exact"], row["approximation"]
        require(row["exact_off"] <= exact+1e-12 and abs(err-exact) <= approx+1e-12
                and approx <= err+exact+1e-12
                and abs(row["off"]-row["exact_off"]) <= approx+1e-12,
                (219, key, "attribution triangle"))


def _records():
    data = {}
    for (s, t, m), row in zip(product(SEEDS, CASES, MODELS), archive(219, 384), strict=True):
        key = t, s, m
        _fit(row, key)
        data[key] = row
    for field in ("data", "game"):
        require(len({r[field] for r in data.values()}) == 48, (219, field, "distinct designs"))
    for t, s in product(CASES, SEEDS):
        matched = {m: data[t, s, m] for m in MODELS}
        for field in ("data", "game", "bayes", "noise", "zero"):
            require(len({r[field] for r in matched.values()}) == 1, (219, t, s, field, "pairing"))
        _truth(matched["scaled"], (t, s, "scaled"))
        # Path stopping depends on that path's own loss curve. Exempt the
        # altered slots, including all composite slots in the axis-only arm.
        for m, shared in (("axis_only", (0, 2, 4)), ("projected", (0, 2, 3, 4, 5)),
                          ("aligned", (0, 2, 3, 4)), ("hybrid", (0, 2, 3, 4))):
            require(all(matched[m]["rounds"][i] == matched["scaled"]["rounds"][i] for i in shared),
                    (219, t, s, m, "unchanged trajectories"))
    return data


def check219():
    _settings()
    for case in CASES:
        _games(case)
    data = _records()
    averages = []
    for case, model in product(CASES, MODELS):
        fits = [data[case, s, model] for s in SEEDS]
        averages.append(dict(case=case, model=model, **{
            field: mean(r[field] for r in fits) if field in fits[0] else None
            for field in FIELDS + EXACT + BRANCH}))
    _csv(219, "means", "case model", averages)

    # The family comprises eight comparisons. The same multiplier is reported
    # on the additional diagnostic contrasts without extending that guarantee.
    critical = student(len(SEEDS)-1, 1.-.05/(2*len(PRIMARY)*len(METRICS)))
    effects, upper = [], {}
    for case, metric, rival in product(CASES, METRICS, MODELS[1:]):
        d = [data[case, s, "scaled"][metric]-data[case, s, rival][metric] for s in SEEDS]
        center, width = mean(d), critical * stdev(d)/sqrt(len(d))
        effects.append(dict(case=case, metric=metric, rival=rival, delta=center,
                            low=center-width, high=center+width,
                            wins=sum(x < -1e-12 for x in d), losses=sum(x > 1e-12 for x in d)))
        if case == "visible" and rival in PRIMARY:
            upper[metric, rival] = center+width
    _csv(219, "effects", "case metric rival", effects)
    require(set(upper) == set(product(METRICS, PRIMARY)), "219 primary contrasts")
    count = sum(x < 0 for x in upper.values())
    print("219 verified 384 fits, 48 paired games, 24 averages and 42 contrasts.")
    print(f"219 visible has {count}/8 negative upper bounds. "
          f"Largest upper bound {max(upper.values()):.10g}. Joint gate {count == 8}.")


if __name__ == "__main__":
    check219()
