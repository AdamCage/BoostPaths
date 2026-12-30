"""Post-hoc metric comparison for 194, using only rounded task scores and the registry."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
from itertools import product
import json
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean, median, stdev
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.joint115.verify import RESULTS, require, student


OUT = RESULTS / "194"
INPUTS = {"protocol.json": "84c86bae2301c5f924fb8866789b55152f36cdd328b509fb15abc05b84ecb620",
          "tasks.csv": "f01a8727c12149c6b55920ca06525b6b3a58d17fd7e3240ac3621aaeb05a53d2"}
CANDIDATE = "evidence"
LIBRARIES = ("catboost", "lightgbm", "xgboost")
MODELS = (CANDIDATE, "uniform", *LIBRARIES)
METRICS = ("auc", "logloss")
CASES = ("both", "auc_only", "logloss_only", "neither", "tie")


def _read():
    for path, digest in INPUTS.items():
        require(sha256((OUT/path).read_bytes()).hexdigest() == digest, (194, path, "changed input"))
    cfg = json.loads((OUT/"protocol.json").read_bytes())
    panels = cfg["panels"]
    groups = {t: p for p, tasks in panels.items() if p != "all" for t in tasks}
    require(cfg["models"] == list(MODELS) and cfg["primary"] == CANDIDATE
            and set(panels["all"]) == set(groups) and len(groups) == 24
            and all(len(v) == 8 for p, v in panels.items() if p != "all"), "194 panels")
    with (OUT/"tasks.csv").open(encoding="utf-8-sig", newline="") as stream:
        data = list(csv.DictReader(stream))
    values = {(r["task"], r["model"]): {k: float(r[k]) for k in METRICS} for r in data}
    require(set(values) == set(product(groups, MODELS)) and len(values) == len(data)
            and all(0 <= r["auc"] <= 1 and 0 <= r["logloss"] < float("inf") for r in values.values()),
            "194 score grid")
    for t, m in values:
        for k in METRICS:
            sign = -1 if k == "auc" else 1
            gaps = [sign*(values[t, other][k]-values[t, m][k]) for other in MODELS if other != m]
            values[t, m][k+"_rank"] = 1 + sum((v < 0)+.5*(v == 0) for v in gaps)
    require(all(float(r["rank"]) == values[r["task"], r["model"]]["logloss_rank"] for r in data),
            "194 published loss ranks")
    return panels, groups, values


def _case(auc, loss):
    if min(abs(auc), abs(loss)) <= 1e-12:
        return "tie"
    if auc > 0:
        return "both" if loss < 0 else "auc_only"
    return "logloss_only" if loss < 0 else "neither"


def rows():
    panels, group, x = _read()
    tasks = panels["all"]
    results = []
    for rival in (*LIBRARIES, "uniform"):
        diff = {k: {t: x[t, CANDIDATE][k]-x[t, rival][k] for t in tasks} for k in METRICS}
        cases = {t: _case(diff["auc"][t], diff["logloss"][t]) for t in tasks}
        for panel, names in panels.items():
            summary = dict(scope="summary", panel=panel, task="", rival=rival, n=len(names))
            for k, by_task in diff.items():
                sample = [by_task[t] for t in names]
                summary[k+"_delta"] = mean(sample)
                summary[k+"_median"] = median(sample)
                for role, m in [("candidate", CANDIDATE), ("rival", rival)]:
                    summary[k+"_"+role] = mean(x[t, m][k] for t in names)
                    summary[k+"_rank_"+role] = mean(x[t, m][k+"_rank"] for t in names)
                if panel != "all":
                    summary[k+"_without"] = mean(v for t, v in by_task.items() if t not in names)
                elif rival in LIBRARIES:
                    # A separate, exploratory family of two metrics x three libraries.
                    radius = student(len(sample)-1, 1-.025/6)*stdev(sample)/sqrt(len(sample))
                    summary[k+"_low"] = mean(sample)-radius
                    summary[k+"_high"] = mean(sample)+radius
            for case in CASES:
                summary[case] = sum(cases[t] == case for t in names)
            results.append(summary)
        for t in tasks:
            record = dict(scope="task", panel=group[t], task=t, rival=rival, n=1, case=cases[t])
            for k, by_task in diff.items():
                record[k+"_delta"] = by_task[t]
                record[k+"_without"] = mean(v for u, v in by_task.items() if u != t)
                for role, m in [("candidate", CANDIDATE), ("rival", rival)]:
                    record[k+"_"+role] = x[t, m][k]
                    record[k+"_rank_"+role] = x[t, m][k+"_rank"]
            results.append(record)
    return results


def _encode(data):
    stream = StringIO(newline="")
    fields = ["scope", "panel", "task", "rival", "n", "case", *CASES]
    fields.extend(k+"_"+name for k in METRICS for name in
                  ("candidate", "rival", "delta", "median", "low", "high", "without",
                   "rank_candidate", "rank_rival"))
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in data:
        require(all(isfinite(v) for v in row.values() if isinstance(v, float)), "194 nonfinite ranking")
        writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v for k, v in row.items()})
    return stream.getvalue().encode()


def verify():
    data = rows()
    require((OUT/"ranking.csv").read_bytes() == _encode(data), "194 changed ranking table")
    for rival in MODELS[1:]:
        block = [r for r in data if r["rival"] == rival]
        total, = [r for r in block if r["panel"] == "all"]
        singles = [r for r in block if r["scope"] == "task"]
        require(len(singles) == 24 and len(block) == 28 and sum(total[c] for c in CASES) == 24,
                (rival, "194 source count"))
        for k in METRICS:
            for r in block:
                if r is total:
                    continue
                restored = (r["n"]*r[k+"_delta"]+(24-r["n"])*r[k+"_without"])/24
                require(abs(restored-total[k+"_delta"]) <= 1e-14, (rival, k, "194 omitted sources"))
    print(f"194 ranking verified {len(data)} rows including 96 paired source contrasts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    if parser.parse_args().build:
        (OUT/"ranking.csv").write_bytes(_encode(rows()))
    verify()
