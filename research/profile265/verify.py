"""Audit study 265 without dependencies, source observations or fitted models."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.profile265 import tables, ledger as l
from research.profile265.ledger import require, hash_file, encode, save, OUT

MANIFEST = OUT/"manifest.json"
REPORT = ROOT/"output/pdf/ProfileBoost.pdf"
ANALYSIS = "1575bf5988b648965b2868bd7190fcd190d3e881ff5271325f42a025bd47d958"
SIMULATION = "214de2eeed421368c06f87e392138179b75d1c7466092093ca559c2ff2eacafb"


def hashes():
    files = [REPORT, ROOT/"research/265.md", ROOT/"research/shift239/paper.py",
             ROOT/"results/257/protocol.json", ROOT/"results/258/sources.json"]
    files.extend((ROOT/"tests").glob("test_profile265*.py"))
    files.extend((ROOT/"src/boostpaths/profile_paths").glob("*.py"))
    files.extend(f for f in (ROOT/"research/profile265").iterdir() if f.suffix in (".md", ".py"))
    files.extend(f for f in OUT.iterdir() if f.is_file() and f != MANIFEST)
    return {f.relative_to(ROOT).as_posix(): hash_file(f) for f in files}


def rows(stem):
    with (OUT/f"{stem}.csv").open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def verdict():
    stats = {r["method"]: r for r in rows("summary") if r["panel"] == "all"}
    paired = {r["rival"]: r for r in rows("paired") if r["panel"] == "all"}
    primary = stats["profile"]
    results = {}
    for m in l.LIBS:
        v, rival = paired[m], stats[m]
        require(abs(float(v["delta"])-(float(primary["loss"])-float(rival["loss"]))) < 1.e-10,
                "Inconsistent comparison")
        results[m] = dict(lower=float(v["delta"]) < 0., majority=int(v["wins"]) >= 12,
                          holm=float(v["holm3"]) <= .05,
                          mass90=float(primary["mass90"]) <= float(rival["mass90"]),
                          fixed10=float(primary["fixed10"]) >= float(rival["fixed10"]))
    games = [v for v in rows("games") if v["method"] == "profile"]
    params, parts = rows("calibration"), rows("growth")
    require(len(games) == 69 and len(params) == 690 and len(parts) == 1242
            and len(rows("folds")) == 69*len(tables.METHODS), "Table counts")
    same = [v for v in games if v["kind"] == "exact"]
    wide = [v for v in games if v["kind"] == "sample"]
    require(len(same) == 24 and len(wide) == 45, "Game regimes")
    diagnostics = {}
    controls = {}
    for k in l.ARMS:
        group = [v for v in parts if v["method"] == k]
        diagnostics[k] = {key: sum(int(v[key]) for v in group)
            for key in ("nodes", "trees", "selected", "multiple", "resumed", "cut_after",
                        "cut_residual", "field_after", "field_residual")}
        if k != "profile":
            controls[k] = dict(lower=float(paired[k]["delta"]) < 0., majority=int(paired[k]["wins"]) >= 12)
    require(len(rows("mechanism")) == 23 and len(rows("resources")) == 621
            and len(rows("games")) == 759 and len(rows("by_task")) == 253
            and len(rows("summary")) == 110 and len(rows("paired")) == 100, "Diagnostic counts")
    for r in rows("mechanism"):
        require(abs(float(r["residual_vs_after"])+float(r["vs_residual"])-float(r["vs_after"])) < 1.e-10
                and 0 <= float(r["extra_fraction"]) <= 1, "Mechanism contrasts")
    return dict(criteria=results, joint=all(all(v.values()) for v in results.values()),
        controls=controls, mechanism=all(all(v.values()) for v in controls.values()),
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
    require(hash_file(l.LOCK) == "761ee2c4c4312381f23cc3bc18259c968277c8ed7fbd7718a0c09ba383029359",
            "Registered validation decisions")
    target = dict(jobs=207, evaluations=hash_file(l.EVAL), lock=hash_file(l.LOCK))
    require(l.REPLAY.read_bytes() == encode(target), "Missing independent replay receipt")
    require(hash_file(OUT/"simulation.csv") == SIMULATION and len(rows("simulation")) == 96,
            "Simulation digest mismatch")
    for name, blob in tables.build().items():
        require((OUT/name).read_bytes() == blob, f"Table mismatch {name}")
    result = verdict()
    if seal:
        save(OUT/"checks.json", encode(result))
        save(MANIFEST, encode(hashes()))
    require((OUT/"checks.json").read_bytes() == encode(result), "Conclusion mismatch")
    print("Verified 23 tasks, 69 folds, 2484 new trajectories and 345 new scores with attribution audits.")
    print(encode(result).decode().strip())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", action="store_true", help="Write the original evidence manifest once")
    verify(parser.parse_args().seal)
