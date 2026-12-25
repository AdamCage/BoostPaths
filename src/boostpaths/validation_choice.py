"""Use trajectory statistics to resolve validation near-ties (022)."""
import numpy as np

from .selection import (ALGORITHMS, CRITERIA, cohort, design, estimate, execute, fit_default,
                        panel_info, parser, size_match, unique)


def choose(rows):
    ordered = sorted(unique(rows), key=lambda r: (r["validation"], r["start"]))
    best = ordered[0]
    other = next((r for r in ordered[1:] if r["validation"]-best["validation"] <= .001
                  and size_match(best, r)), best)
    picks = {k: (other if other[k] < best[k] else best)["start"] for k in CRITERIA}
    return dict(leader=best["start"], alternate=other["start"], **picks)


def compare(rows):
    picks = choose(rows)
    best = rows[picks["leader"]]
    other = rows[picks["alternate"]]
    info = dict(panel_info(rows), **picks, paired=int(best is not other),
                changed=int(picks["C"] != picks["leader"]))
    for field in ("test", "risk", "train", "validation"):
        info["leader_"+field] = best[field]
        for rule in CRITERIA:
            info[rule+"_"+field] = rows[picks[rule]][field]-best[field]
        info["random_"+field] = (other[field]-best[field])/2
        info["C_random_"+field] = info["C_"+field]-info["random_"+field]
        info["C_Cpi_"+field] = info["C_"+field]-info["Cpi_"+field]
    yield info


def simulate(task):
    return cohort(task, 32, choose, fit_default, validation=True)


def aggregate(rows, seed):
    conditional = [r for r in rows if r["paired"]]
    return dict(histories=len(rows), covered=len(conditional), changed=sum(r["changed"] for r in rows),
                effects={k: estimate(rows, k, seed) for k in rows[0]
                         if k.endswith(("_test", "_risk", "_validation", "_train"))},
                conditional={k: estimate(conditional, k, seed) for k in rows[0]
                             if k.endswith(("_test", "_risk"))})


def summarize(panel):
    groups = {a: aggregate([r for r in panel if r["engine"] == a], 22001) for a in ALGORITHMS}
    return dict(primary=groups["catboost"]["effects"]["C_test"], groups=groups)


if __name__ == "__main__":
    execute(22, design(22, 32, [(a, "bounded", 1000) for a in ALGORITHMS]),
            32, simulate, compare, summarize, ["validation_choice"], parser().parse_args())
