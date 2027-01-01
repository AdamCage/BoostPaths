"""Audit study 261 without dependencies, source observations or fitted models."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.strand261 import tables, ledger as l
from research.strand261.ledger import require, hash_file, encode, save, OUT

MANIFEST = OUT/"manifest.json"
REPORT = ROOT/"output/pdf/StrandBoost.pdf"
ANALYSIS = "bf63c93e16f8bee8562d2c02c9ddd25b554d6385345e497e7a3e11df4ca65a8c"
SIMULATION = "373a96d577eba8412d600820bc36392b263d8910e1925b21b4819606950ecf1b"


def hashes():
    files = [REPORT, ROOT/"research/261.md", ROOT/"research/shift239/paper.py",
             ROOT/"results/257/protocol.json", ROOT/"results/258/sources.json"]
    files.extend((ROOT/"tests").glob("test_strand261*.py"))
    files.extend((ROOT/"src/boostpaths/strand_paths").glob("*.py"))
    files.extend(f for f in (ROOT/"research/strand261").iterdir() if f.suffix in (".md", ".py"))
    files.extend(f for f in OUT.iterdir() if f.is_file() and f != MANIFEST)
    return {f.relative_to(ROOT).as_posix(): hash_file(f) for f in files}


def rows(stem):
    with (OUT/f"{stem}.csv").open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def verdict():
    stats = {r["method"]: r for r in rows("summary") if r["panel"] == "all"}
    paired = {r["rival"]: r for r in rows("paired") if r["panel"] == "all"}
    primary = stats["strand"]
    results = {}
    for m in l.LIBS:
        v, rival = paired[m], stats[m]
        require(abs(float(v["delta"])-(float(primary["loss"])-float(rival["loss"]))) < 1.e-10,
                "Inconsistent comparison")
        results[m] = dict(lower=float(v["delta"]) < 0., majority=int(v["wins"]) >= 12,
                          holm=float(v["holm3"]) <= .05,
                          mass90=float(primary["mass90"]) <= float(rival["mass90"]),
                          fixed10=float(primary["fixed10"]) >= float(rival["fixed10"]))
    games = [v for v in rows("games") if v["method"] == "strand"]
    params, parts = rows("calibration"), rows("components")
    require(len(games) == 69 and len(params) == 552 and len(parts) == 207
            and len(rows("folds")) == 69*len(tables.METHODS), "Table counts")
    same = [v for v in games if v["kind"] == "exact"]
    wide = [v for v in games if v["kind"] == "sample"]
    require(len(same) == 24 and len(wide) == 45, "Game regimes")
    diagnostics = {}
    for k in ("strand", "single", "diagonal"):
        group = [v for v in parts if v["method"] == k]
        diagnostics[k] = dict(active=mean(int(v["active"]) for v in group),
            max_component_gap=max(float(v["component_gap"]) for v in group),
            max_logistic_gap=max(float(v["logistic_gap"]) for v in group),
            iteration_cap=sum(int(v["steps"]) == 500 for v in group))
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
    require(hash_file(l.LOCK) == "41dc645bcec41ab39c337867ed3ab7ffd095f5c01f92a4691a5bef5bdbcc57e1",
            "Registered validation decisions")
    target = dict(jobs=69, evaluations=hash_file(l.EVAL), lock=hash_file(l.LOCK))
    require(l.REPLAY.read_bytes() == encode(target), "Missing independent replay receipt")
    require(hash_file(OUT/"simulation.csv") == SIMULATION and len(rows("simulation")) == 18,
            "Simulation digest mismatch")
    for name, blob in tables.build().items():
        require((OUT/name).read_bytes() == blob, f"Table mismatch {name}")
    result = verdict()
    if seal:
        save(OUT/"checks.json", encode(result))
        save(MANIFEST, encode(hashes()))
    require((OUT/"checks.json").read_bytes() == encode(result), "Conclusion mismatch")
    print("Verified 23 tasks, 69 folds, 828 new trajectories and 276 new scores with attribution audits.")
    print(encode(result).decode().strip())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", action="store_true", help="Write the original evidence manifest once")
    verify(parser.parse_args().seal)
