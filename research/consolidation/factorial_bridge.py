"""Post-hoc sensitivity replacing A and D by already scored fixed 261 aggregates.

No access to examples, models or predictions. The original, registered contrasts
and node/CPU controls remain unchanged. The mixed-implementation comparison
must not be mistaken for a second independently trained factorial design.
"""
import csv
from collections import defaultdict

import numpy as np
from threadpoolctl import threadpool_limits

from . import factorial as f
from . import statistics as stats


BRIDGE = dict(A="tree261", D="strand261", E="bare262", H="weave262")


def read_table(panel):
    with (f.OUT / panel / "tasks.csv").open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def index(rows, mode, methods):
    result = {}
    geometry = {}
    for r in rows:
        k = r["task"], r["method"]
        if r["mode"] != mode or k[1] not in methods:
            continue
        if k in result or r["panel"] != "D" or int(r["failures"]) or int(r["folds"]) < 1:
            raise ValueError("Invalid task-level bridge")
        result[k] = float(r["loss"])
        item = r["family"], int(r["folds"])
        if geometry.setdefault(k[0], item) != item or not 0 <= result[k] < np.inf:
            raise ValueError("Inconsistent task-level bridge")
    if len(geometry) < 2 or len(result) != len(geometry)*len(methods):
        raise ValueError("Missing or repeated method")
    return result, geometry


def summarize(registered, direct):
    cells, roster = index(registered, "factorial", f.EXPECTED)
    native, coverage = index(direct, "fixed", tuple(BRIDGE.values()))
    if coverage != roster:
        raise ValueError("Incompatible task rosters")
    check = []
    members = defaultdict(list)
    for task, (family, n) in sorted(roster.items()):
        members[family].append(task)
        for k, method in BRIDGE.items():
            a, b = cells[task, k], native[task, method]
            check.append(dict(task=task, family=family, folds=n, arm=k, direct=method,
                              factorial=a, fixed=b, difference=a-b))
    if len(members) < 2:
        raise ValueError("At least two independent families needed")
    scores = {}
    for family, tasks in sorted(members.items()):
        base = {arm: np.mean([cells[t, arm] for t in tasks]) for arm in f.EXPECTED}
        changed = dict(base)
        for arm in ("A", "D"):
            changed[arm] = np.mean([native[t, BRIDGE[arm]] for t in tasks])
        scores[family] = f.contrasts(base), f.contrasts(changed)
    keys = [k for k in next(iter(scores.values()))[0] if "_" not in k]
    frequencies = stats._frequency_matrix(len(scores))
    results = []
    with threadpool_limits(limits=1):
        for k in keys:
            original, substituted = np.array([[a[k], b[k]] for a, b in scores.values()]).T
            lo, hi = np.quantile(frequencies @ substituted, [.025, .975])
            results.append(dict(contrast=k, families=len(scores), original=original.mean(),
                                substitute=substituted.mean(), change=(substituted-original).mean(),
                                low=lo, high=hi, **stats._signs(substituted)))
    return check, results


def main():
    check, effects = summarize(read_table("factorial"), read_table("D"))
    path = f.OUT / "bridge"
    path.mkdir(exist_ok=True)
    stats._write(path, "task_differences.csv", check, "D")
    stats._write(path, "substitute_261.csv", effects, "D")
    print("Descriptive sensitivity only:", len(check), "task pairs,", len(effects), "contrasts")


if __name__ == "__main__":
    main()
