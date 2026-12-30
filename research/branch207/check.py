"""Audit the archived shifted-parity experiment using the standard library.

The records permit independent paired aggregation and checks on the measured
quantities. Recovering predictions or explanation vectors from their digests
requires the separate replay.
"""
from itertools import product
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.align198.check import EXACT, FIELDS, METRICS, _registry, _validate
from research.confirm143.check_bench import LIBS, _csv, _sha
from research.confirm143.check_scale import _protocol
from research.joint115.verify import archive, require, student


PLAN = "c88eba7c1dac9ff9776ce65fef335df3505f8b328fb819f541ca343c066037e0"
CASES = ("interior", "edge", "partial", "varying", "main")
MODELS = ("hybrid", "refine", *LIBS, "grow")
SEEDS = tuple(range(207011, 207027))


def _settings():
    require(_sha(207) == PLAN, "207 protocol changed")
    cfg = _protocol(207)
    _, prior_seeds = _registry()
    seal = _protocol(201)
    require(tuple(cfg["order"]) == CASES and tuple(cfg["models"]) == MODELS
            and tuple(cfg["seeds"]) == SEEDS and not set(SEEDS).intersection(prior_seeds)
            and cfg["cap"] == 128 and seal["candidate"]["alignment"] == "refine"
            and tuple(seal["libraries"]) == LIBS, "207 experiment design")


def _records():
    data = {}
    grid = product(SEEDS, CASES, MODELS)
    for (s, t, m), row in zip(grid, archive(207, 480), strict=True):
        key = t, s, m
        require((row["case"], row["seed"], row["model"]) == key, (207, key, "run order"))
        # Reuse the entropy and schedule checks of 198 on a local copy. The
        # three new parity laws have the same |logit|. Both growth modes only
        # alter the two scheduled paths. Preserve the actual keys for contrasts.
        law = "four" if t in ("interior", "edge", "partial") else t
        arm = "refine" if m in ("hybrid", "grow") else m
        _validate(dict(row, case=law, model=arm), (law, s, arm))
        data[key] = row
    for t in CASES:
        for field in ("data", "game"):
            require(len({data[t, s, "hybrid"][field] for s in SEEDS}) == len(SEEDS),
                    (207, t, field, "duplicate samples"))
        for s in SEEDS:
            for field in ("data", "game", "bayes", "zero", "noise"):
                require(len({data[t, s, m][field] for m in MODELS}) == 1,
                        (207, t, s, field, "unpaired"))
    return data


def _summaries(data):
    averages = []
    for case, model in product(CASES, MODELS):
        group = [data[case, seed, model] for seed in SEEDS]
        row = dict(case=case, model=model)
        row.update({field: mean(r[field] for r in group) for field in FIELDS})
        for field in EXACT:
            row[field] = None if model in LIBS else mean(r[field] for r in group)
        row["modified"] = None if model in LIBS else mean(sum(r["aligned"]) for r in group)
        averages.append(row)
    _csv(207, "means", "case model", averages)

    # Paired across seeds within one law. The critical value is held fixed
    # for the descriptive contrasts alongside the eight primary tests.
    effects = []
    critical = student(len(SEEDS) - 1, 1 - .025/8)
    for case, metric, rival in product(CASES, METRICS, MODELS[1:]):
        d = [data[case, s, "hybrid"][metric] - data[case, s, rival][metric] for s in SEEDS]
        center, width = mean(d), critical * stdev(d) / sqrt(len(d))
        effects.append(dict(case=case, metric=metric, rival=rival, delta=center,
                            low=center-width, high=center+width,
                            wins=sum(v < -1e-12 for v in d), losses=sum(v > 1e-12 for v in d)))
    _csv(207, "effects", "case metric rival", effects)
    return effects


def check207():
    _settings()
    effects = _summaries(_records())
    upper = {(e["metric"], e["rival"]): e["high"] for e in effects
             if e["case"] == "interior" and e["rival"] != "grow"}
    require(set(upper) == set(product(METRICS, ("refine", *LIBS))), "207 primary comparisons")
    count = sum(x < 0 for x in upper.values())
    print("207 verified 480 fits, 30 averages and 50 paired contrasts.")
    print(f"207 interior has {count}/8 negative upper bounds. "
          f"Largest upper bound {max(upper.values()):.10g}. Joint gate {count == 8}.")


if __name__ == "__main__":
    check207()
