"""Independent arithmetic and content checks for the complete 143-156 series."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.confirm143 import check_bench as comparison, check_scale as scale
from research.joint115.verify import RESULTS, archive, close, require, student, table

FOLDERS = ("confirm143", "stream144", "scale145", "native146", "shift147", "prune148",
           "ranks149", "norm150", "million151", "clusters152", "sensitivity153", "grouped154",
           "partition155", "branch156")
MODULES = ("streamed", "table_snapshot", "rank_certificate", "clustered", "split_transfer",
           "partition_table", "branch_table")
MANIFEST = RESULTS/"156/manifest.json"


def hashes():
    paths = {ROOT/f"src/boostpaths/{m}.py" for m in MODULES}
    paths.add(RESULTS/"142/manifest.json")
    for number, name in enumerate(FOLDERS, 143):
        paths.add(ROOT/f"research/{number}.md")
        paths.update(p for p in (ROOT/"research"/name).iterdir() if p.suffix in (".md", ".py"))
        paths.update((ROOT/"tests").glob(f"test_*{number}*.py"))
        paths.update(p for p in (RESULTS/str(number)).rglob("*") if p != MANIFEST and
                     p.suffix in (".json", ".jsonl", ".gz", ".csv", ".html"))
    result = {}
    for p in sorted(paths):
        data = p.read_bytes()
        if p.suffix in (".py", ".md", ".html", ".jsonl"):
            data = data.replace(b"\r\n", b"\n")
        result[p.relative_to(ROOT).as_posix()] = sha256(data).hexdigest()
    return result


def compare(row, delta, tests=1, prefix=""):
    avg = mean(delta)
    radius = student(len(delta)-1, 1-.025/tests)*stdev(delta)/sqrt(len(delta))
    close(row["delta"], avg)
    close(row[prefix+"low"], avg-radius)
    close(row[prefix+"high"], avg+radius)
    require(int(row["wins"]) == sum(x < -1e-12 for x in delta), "Wrong wins")
    require(int(row["losses"]) == sum(x > 1e-12 for x in delta), "Wrong losses")


def migration():
    for tag in (147, 148):
        path = RESULTS/str(tag)
        first = json.loads((path/"protocol-v1.json").read_bytes())
        current = json.loads((path/"protocol.json").read_bytes())
        for field in ("files", "sources"):
            if field not in current:
                continue
            fresh = current[field]
            for p, digest in fresh.items():
                target = p.replace("/split_transfer.py", "/transfer.py")
                data = (ROOT/p).read_bytes()
                if p.endswith((".py", ".md")):
                    data = data.replace(b"\r\n", b"\n")
                require(sha256(data).hexdigest() == digest, f"Changed {p}")
                if p in ("research/shift147/run.py", "research/shift147/plan.md",
                         "research/prune148/run.py", "research/prune148/plan.md"):
                    data = data.replace(b"/split_transfer.py", b"/transfer.py")
                    data = data.replace(b"boostpaths.split_transfer import", b"boostpaths.transfer import")
                if p == "results/147/protocol.json":
                    data = (RESULTS/"147/protocol-v1.json").read_bytes()
                require(sha256(data).hexdigest() == first[field][target], f"Changed pre-migration {p}")
            current[field] = first[field]
        require(current == first, "Registration settings changed during module move")


def check147():
    migration()
    records = archive(147, 1152)
    by = {}
    for r in records:
        q, s, seed = key = r["q"], r["shift"], r["seed"]
        require(key not in by and len(r["scores"]) == 6, "147 duplicates")
        by[key] = r["scores"]
        for trial in r["scores"].values():
            require(0 <= trial["error"] <= 1e-8 and min(trial["risks"]) >= r["bayes"]-1e-12,
                    "147 risk or explanation")
    seeds = range(147001, 147129)
    for r in table(147, "cells", 54):
        cases = [by[float(r["q"]), float(r["shift"]), i][r["model"]] for i in seeds]
        close(r["multi"], mean(a["kind"] > 1 for a in cases))
        close(r["levels"], mean(a["levels"] for a in cases))
        for j, k in enumerate((1, 4, 16, 64)):
            close(r[f"risk{k}"], mean(a["risks"][j] for a in cases))
    for r in table(147, "effects", 40)+table(147, "means", 1):
        j = (1, 4, 16, 64).index(int(r["step"]))
        keys = [(.125, .2), (.875, -.2)] if r["q"] == "joint" else [(float(r["q"]), float(r["shift"]))]
        delta = [mean(by[q, s, i]["profile"]["risks"][j]-by[q, s, i]["fixed"]["risks"][j]
                      for q, s in keys) for i in seeds]
        compare(r, delta)
        if "passed" in r:
            require(r["passed"] == str(float(r["high"]) < 0), "147 primary outcome")
    print("147 verified nine regimes, six algorithms and the paired shift comparison.")


def check148():
    panel = json.loads((RESULTS/"131/protocol.json").read_bytes())
    scores = defaultdict(dict)
    for r in archive(148, 480):
        t, m, s = r["task"], r["model"], r["seed"]
        d = panel["splits"][t][str(s)]
        require(all(r[k] == d[k] for k in ("data_hash", "rows_hash", "split_hash", "groups_hash")),
                "148 design changed")
        require(r["error"] <= 1e-8 and 0 <= r["continued"] <= r["multi"] <= r["levels"] <= 4*r["rounds"],
                "148 geometry")
        require(r["levels"]+r["unfilled"] == 4*r["rounds"] and len(r["per_level"]) == 4, "148 counts")
        require(s not in scores[t, m], "Duplicate split")
        scores[t, m][s] = r
    for r in table(148, "tasks", 160):
        values = list(scores[r["task"], r["model"]].values())
        require(len(values) == 3, "148 seeds")
        for k in ("auc", "brier", "logloss", "levels", "continued", "multi", "unfilled", "nonpositive"):
            close(r[k], mean(a[k] for a in values))
    get = lambda t, m: mean(a["logloss"] for a in scores[t, m].values())
    for r in table(148, "effects", 6):
        d = [get(t, r["model"])-get(t, r["reference"]) for t in panel["tasks"]]
        compare(r, d)
        compare(r, d, 6, "adjusted_")
    print("148 verified original split hashes, 480 fits and six contrasts.")


def check152():
    panel = json.loads((RESULTS/"152/protocol.json").read_bytes())
    scores, seen = {}, {}
    for r in archive(152, 78):
        t, m = r["task"], r["model"]
        require(all(r[k] == v for k, v in panel["design"][t].items()), "152 units or design")
        if m != "cat_whole":
            require(r["error"] <= 1e-8 and seen.setdefault(t, r["curves_hash"]) == r["curves_hash"],
                    "Changed pilot curves")
        scores[t, m] = r["logloss"]
    for r in archive(143, 816):
        if r["outer"] == r["seed"] == 143011 and r["model"] in ("concentrated", "catboost"):
            scores[r["task"], r["model"]] = r["logloss"]
    for r in table(152, "tasks", 130):
        close(r["logloss"], scores[r["task"], r["model"]])
    for r in table(152, "effects", 6):
        compare(r, [scores[t, r["model"]]-scores[t, r["reference"]] for t in panel["tasks"]])
    print("152 verified grouping identities, unchanged pilot curves and six comparisons.")


def check156():
    designs = {r["task"]: r["design"] for r in archive(155, 45)}
    scores = {(r["task"], r["model"]): float(r["logloss"]) for r in table(155, "tasks", 49)}
    for r in archive(156, 14):
        t, m = r["task"], r["model"]
        require(r["design"] == designs[t] and r["error"] <= 1e-8, "156 design or attribution")
        ratios = []
        for v in r["structure"]:
            require(0 <= v["continued"] <= v["different"] <= v["levels"], "156 geometry")
            if m == "shared":
                require(v["different"] == 0, "Control has multiple routes")
            ratios.append(v["different"]/max(v["levels"], 1))
        close(r["weighted"], sum(x*y for x, y in zip(ratios, r["weights"], strict=True)))
        scores[t, m] = r["logloss"]
    for r in table(156, "tasks", 42):
        close(r["logloss"], scores[r["task"], r["model"]])
    for r in table(156, "means", 6):
        close(r["logloss"], mean(scores[t, r["model"]] for t in designs))
    for r in table(156, "contrasts", 5):
        compare(r, [scores[t, "local"]-scores[t, r["reference"]] for t in designs])
    print("156 verified all seven paired designs and five contrasts.")


def check_all():
    comparison.check143()
    scale.check144()
    scale.check145()
    comparison.check146()
    check147()
    check148()
    scale.check149()
    scale.check150()
    scale.check151()
    check152()
    comparison.check153()
    comparison.check154()
    scale.check155()
    check156()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", action="store_true")
    args = parser.parse_args()
    check_all()
    actual = hashes()
    if args.seal:
        with MANIFEST.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(actual, f, indent=2, ensure_ascii=False, sort_keys=True)
            f.write("\n")
    require(actual == json.loads(MANIFEST.read_bytes()), "Changed or missing material")
    print("Verified", len(actual), "hashes for studies 143 through 156.")


if __name__ == "__main__":
    main()
