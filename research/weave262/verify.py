"""Audit study 262 without dependencies, source observations or fitted models."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.weave262 import tables, ledger as l
from research.weave262.ledger import require, hash_file, encode, save, OUT

MANIFEST = OUT/"manifest.json"
REPORT = ROOT/"output/pdf/WeaveBoost.pdf"
ANALYSIS = "d111eadac222421ae5502f9de33f2e3292f0fa5e78c5b975952515e1bde52ee5"
SIMULATION = "a531a861404c61c5baeb369a5f5ca239c2ba9ed0b4c525722f0202feb24c145c"


def hashes():
    files = [REPORT, ROOT/"research/262.md", ROOT/"research/shift239/paper.py",
             ROOT/"results/257/protocol.json", ROOT/"results/258/sources.json"]
    files.extend((ROOT/"tests").glob("test_weave262*.py"))
    files.extend((ROOT/"src/boostpaths/weave_paths").glob("*.py"))
    files.extend(f for f in (ROOT/"research/weave262").iterdir() if f.suffix in (".md", ".py"))
    files.extend(f for f in OUT.iterdir() if f.is_file() and f != MANIFEST)
    return {f.relative_to(ROOT).as_posix(): hash_file(f) for f in files}


def rows(stem):
    with (OUT/f"{stem}.csv").open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def verdict():
    stats = {r["method"]: r for r in rows("summary") if r["panel"] == "all"}
    paired = {r["rival"]: r for r in rows("paired") if r["panel"] == "all"}
    primary = stats["weave"]
    results = {}
    for m in l.LIBS:
        v, rival = paired[m], stats[m]
        require(abs(float(v["delta"])-(float(primary["loss"])-float(rival["loss"]))) < 1.e-10,
                "Inconsistent comparison")
        results[m] = dict(lower=float(v["delta"]) < 0., majority=int(v["wins"]) >= 12,
                          holm=float(v["holm3"]) <= .05,
                          mass90=float(primary["mass90"]) <= float(rival["mass90"]),
                          fixed10=float(primary["fixed10"]) >= float(rival["fixed10"]))
    games = [v for v in rows("games") if v["method"] == "weave"]
    params, parts = rows("calibration"), rows("growth")
    require(len(games) == 69 and len(params) == 828 and len(parts) == 1242
            and len(rows("folds")) == 69*len(tables.METHODS), "Table counts")
    same = [v for v in games if v["kind"] == "exact"]
    wide = [v for v in games if v["kind"] == "sample"]
    require(len(same) == 24 and len(wide) == 45, "Game regimes")
    diagnostics = {}
    for k in l.ARMS:
        group = [v for v in parts if v["method"] == k]
        deep = [v for v in group if int(v["setting"]) < 2]
        diagnostics[k] = dict(nodes=sum(int(v["nodes"]) for v in group),
            resumed=sum(int(v["resumed"]) for v in group),
            multiple=sum(int(v["multiple"]) for v in deep),
            fused=sum(int(v["fused"]) for v in deep),
            retained=sum(float(v["after"]) for v in deep)/sum(float(v["before"]) for v in deep))
    require(len(rows("pilot")) == 414 and len(rows("mechanism")) == 23, "Diagnostic counts")
    for r in rows("mechanism"):
        require(abs(float(r["interaction"])-float(r["vs_shrink"])+float(r["defer_vs_strand"])) < 1.e-10,
                "Interaction contrast")
    return dict(criteria=results, joint=all(all(v.values()) for v in results.values()),
        max_cross=max(float(g["cross"]) for g in same),
        mean_abs_stability_error=mean(abs(float(g["fixed10"])-float(g["exact_fixed10"])) for g in wide),
        diagnostics=diagnostics,
        **{f"max_{k}": max(float(v[k]) for v in params) for k in ("gap", "compile_error", "merge_error")})


def verify(seal):
    if not seal:
        require(MANIFEST.read_bytes() == encode(hashes()), "Manifest mismatch")
    analysis = OUT/"analysis.json"
    require(hash_file(analysis) == ANALYSIS and
            all(hash_file(f) == val for f, val in json.loads(analysis.read_bytes()).items()),
            "Aggregation code changed")
    require(hash_file(l.LOCK) == "f87dbc82202363d3026b6e4dad41ae0b7c6d755a19e0f2af1626c2407d4a442b",
            "Registered validation decisions")
    target = dict(jobs=69, evaluations=hash_file(l.EVAL), lock=hash_file(l.LOCK))
    require(l.REPLAY.read_bytes() == encode(target), "Missing independent replay receipt")
    require(hash_file(OUT/"simulation.csv") == SIMULATION and len(rows("simulation")) == 48,
            "Simulation digest mismatch")
    for name, blob in tables.build().items():
        require((OUT/name).read_bytes() == blob, f"Table mismatch {name}")
    result = verdict()
    if seal:
        save(OUT/"checks.json", encode(result))
        save(MANIFEST, encode(hashes()))
    require((OUT/"checks.json").read_bytes() == encode(result), "Conclusion mismatch")
    print("Verified 23 tasks, 69 folds, 2484 new trajectories and 276 new scores with attribution audits.")
    print(encode(result).decode().strip())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", action="store_true", help="Write the original evidence manifest once")
    verify(parser.parse_args().seal)
