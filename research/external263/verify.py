"""Audit the transfer study from the archive without dependencies, raw data or fitted trees."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.external263 import tables, ledger as l
from research.external263.ledger import require, hash_file, encode, save, OUT

MANIFEST = OUT/"manifest.json"
REPORT = ROOT/"output/pdf/ExternalTransfer.pdf"
ANALYSIS = "a2a9c77b2e16e8e8f988e2fe3663ca70e4bf25a47f2ac2ec240e114b1a5dbb3c"
LOCK_SHA = "b348ca46408c2381c21c51678af221042545ebc2d448e6ac82a2db8055939957"


def hashes():
    files = [REPORT, ROOT/"research/263.md", ROOT/"research/shift239/paper.py"]
    files.extend((ROOT/"tests").glob("test_external263*.py"))
    files.extend(f for f in (ROOT/"research/external263").iterdir() if f.suffix in (".md", ".py", ".json"))
    files.extend(f for f in OUT.iterdir() if f.is_file() and f != MANIFEST)
    return {f.relative_to(ROOT).as_posix(): hash_file(f) for f in files}


def rows(stem):
    with (OUT/f"{stem}.csv").open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def verdict():
    stats = {r["method"]: r for r in rows("summary") if r["panel"] == "all"}
    paired = {r["rival"]: r for r in rows("paired") if r["panel"] == "all" and r["metric"] == "loss"}
    primary = stats["weave"]
    results = {}
    for m in l.LIBS:
        v, rival = paired[m], stats[m]
        require(abs(float(v["delta"])-(float(primary["loss"])-float(rival["loss"]))) < 1.e-10
                and int(v["wins"])+int(v["losses"])+int(v["ties"]) == 9, "Inconsistent comparison")
        results[m] = dict(lower=float(v["delta"]) < 0., majority=int(v["wins"]) >= 5,
                          holm=float(v["holm3"]) <= .05,
                          mass90=float(primary["mass90"]) <= float(rival["mass90"]),
                          fixed10=float(primary["fixed10"]) >= float(rival["fixed10"]))
    games, params, growth = rows("games"), rows("calibration"), rows("growth")
    require(len(games) == 84 and len(params) == 294 and len(growth) == 21
            and len(rows("folds")) == 210 and len(rows("by_task")) == 90
            and len(rows("resources")) == 105 and len(rows("mechanism")) == 9, "Table counts")
    same = [v for v in games if v["kind"] == "exact" and v["method"] == "weave"]
    wide = [v for v in games if v["kind"] == "sample" and v["method"] == "weave"]
    require(len(same) == 8 and len(wide) == 13, "Game regimes")
    require(sum(int(v["rows"]) for v in rows("mechanism")) == 36927 and
            sum(int(v["units"]) for v in rows("mechanism")) == 28849, "Test coverage")
    for r in rows("mechanism"):
        require(abs(float(r["interaction"])-float(r["vs_strand"])+float(r["bare_vs_tree"])) < 1.e-10,
                "Interaction contrast")
    return dict(criteria=results, joint=all(all(v.values()) for v in results.values()),
        max_cross=max(float(g["cross"]) for g in same),
        max_reconstruction=max(float(g["error"]) for g in games),
        mean_abs_stability_error=mean(abs(float(g["fixed10"])-float(g["exact_fixed10"])) for g in wide),
        max_logistic_gap=max(float(v["logistic_gap"]) for v in growth),
        max_component_gap=max(float(v["component_gap"]) for v in growth),
        iteration_cap=sum(int(v["logistic_steps"]) == 500 for v in growth),
        **{f"max_{k}": max(float(v[k]) for v in params if v[k]) for k in ("gap", "compile_error", "merge_error")})


def verify(seal):
    if not seal:
        require(MANIFEST.read_bytes() == encode(hashes()), "Manifest mismatch")
    analysis = OUT/"analysis.json"
    require(hash_file(analysis) == ANALYSIS and
            all(hash_file(f) == val for f, val in json.loads(analysis.read_bytes()).items()),
            "Aggregation code changed")
    require(hash_file(l.LOCK) == LOCK_SHA, "Registered validation decisions")
    target = dict(jobs=105, evaluations=hash_file(l.EVAL), lock=hash_file(l.LOCK))
    require(l.REPLAY.read_bytes() == encode(target), "Missing independent replay receipt")
    for name, blob in tables.build().items():
        require((OUT/name).read_bytes() == blob, f"Table mismatch {name}")
    result = verdict()
    if seal:
        save(OUT/"checks.json", encode(result))
        save(MANIFEST, encode(hashes()))
    require((OUT/"checks.json").read_bytes() == encode(result), "Conclusion mismatch")
    print("Verified 9 sources, 21 folds, 1260 training paths, 210 scores and 84 game audits.")
    print(encode(result).decode().strip())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", action="store_true", help="Write the original evidence manifest once")
    verify(parser.parse_args().seal)
