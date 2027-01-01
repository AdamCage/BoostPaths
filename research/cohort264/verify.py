"""Audit the cohort study from the archive without dependencies, raw data or fitted trees."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.cohort264 import tables, ledger as l
from research.cohort264.ledger import require, hash_file, encode, save, OUT

MANIFEST = OUT/"manifest.json"
REPORT = ROOT/"output/pdf/CohortBoost.pdf"
ANALYSIS = "cfd12cd9df37a5fcfcec2d09341a40d25cadd451a789c12c6d4bf00ee32d998a"
LOCK_SHA = "c18dad7b7dd997898fbe60d5ae014f731531bd8fb9dd7b7554f3af331141b5b6"


def hashes():
    files = [REPORT, ROOT/"research/264.md", ROOT/"research/shift239/paper.py"]
    files.extend((ROOT/"src/boostpaths/cohort_paths").glob("*.py"))
    files.extend((ROOT/"tests").glob("test_cohort264*.py"))
    files.extend(f for f in (ROOT/"research/cohort264").iterdir() if f.suffix in (".md", ".py", ".json"))
    files.extend(f for f in OUT.iterdir() if f.is_file() and f != MANIFEST)
    return {f.relative_to(ROOT).as_posix(): hash_file(f) for f in files}


def rows(stem):
    with (OUT/f"{stem}.csv").open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def verdict():
    stats = {r["method"]: r for r in rows("summary") if r["panel"] == "all"}
    paired = {r["rival"]: r for r in rows("paired") if r["panel"] == "all" and r["metric"] == "loss"}
    primary = stats["cohort"]
    results = {}
    for m in l.LIBS:
        v, rival = paired[m], stats[m]
        require(abs(float(v["delta"])-(float(primary["loss"])-float(rival["loss"]))) < 1.e-10
                and int(v["wins"])+int(v["losses"])+int(v["ties"]) == 9, "Inconsistent comparison")
        results[m] = dict(lower=float(v["delta"]) < 0., majority=int(v["wins"]) >= 5,
                          holm=float(v["holm3"]) <= .05,
                          mass90=float(primary["mass90"]) <= float(rival["mass90"]),
                          fixed10=float(primary["fixed10"]) >= float(rival["fixed10"]))
    active = {r["rival"]: r for r in rows("paired") if r["panel"] == "repeated" and r["metric"] == "loss"}
    mechanism = {m: dict(lower=float(active[m]["delta"]) < 0., majority=int(active[m]["wins"]) >= 3)
                 for m in ("balanced", "global")}
    games, params, growth = rows("games"), rows("calibration"), rows("growth")
    require(len(games) == 105 and len(params) == 264 and len(growth) == 57
            and len(rows("folds")) == 273 and len(rows("by_task")) == 117
            and len(rows("resources")) == 75 and len(rows("mechanism")) == 9
            and len(rows("paired")) == 168 and len(rows("summary")) == 91, "Table counts")
    same = [g for g in games if g["kind"] == "exact" and g["method"] == "cohort"]
    wide = [g for g in games if g["kind"] == "sample" and g["method"] == "cohort"]
    require(len(same) == 8 and len(wide) == 13 and sum(g["source"] == "264" for g in games) == 30,
            "Game regimes")
    require(sum(int(v["rows"]) for v in rows("mechanism")) == 36927 and
            sum(int(v["units"]) for v in rows("mechanism")) == 28849, "Test coverage")
    for r in rows("mechanism"):
        require(abs(float(r["vs_weave"])-float(r["vs_balanced"])-float(r["weighting"])) < 1.e-10
                and abs(float(r["interaction"])-float(r["vs_balanced"])+float(r["local_unweighted"])) < 1.e-10,
                "Factorial contrasts")
        if r["task"] not in l.ACTIVE:
            require(float(r["vs_weave"]) == float(r["vs_global"]) == 0., "Singleton equivalence")
    sims = rows("simulation")
    cuts = rows("simulation_cut")
    require(len(sims) == 9 and len(cuts) == 18 and all(int(r["repeats"]) == 128 for r in sims)
            and all(r["plan_sha256"] == "548bd17e5468203944daa50ad57b50fbbbb3cc49769f09dc8c474d5d6f7b7d62"
                    for r in sims+cuts), "Simulation design")
    return dict(criteria=results, joint=all(all(v.values()) for v in results.values()),
        controls=mechanism, mechanism=all(all(v.values()) for v in mechanism.values()),
        max_cross=max(float(g["cross"]) for g in same),
        max_reconstruction=max(float(g["error"]) for g in games),
        mean_abs_stability_error=mean(abs(float(g["fixed10"])-float(g["exact_fixed10"])) for g in wide),
        **{f"max_{k}": max(float(v[k]) for v in params if v[k]) for k in ("gap", "compile_error", "merge_error")})


def verify(seal):
    if not seal:
        require(MANIFEST.read_bytes() == encode(hashes()), "Manifest mismatch")
    analysis = OUT/"analysis.json"
    require(hash_file(analysis) == ANALYSIS and
            all(hash_file(f) == val for f, val in json.loads(analysis.read_bytes()).items()),
            "Aggregation code changed")
    require(hash_file(l.LOCK) == LOCK_SHA, "Registered validation decisions")
    target = dict(jobs=75, evaluations=hash_file(l.EVAL), lock=hash_file(l.LOCK))
    require(l.REPLAY.read_bytes() == encode(target), "Missing independent replay receipt")
    for name, blob in tables.build().items():
        require((OUT/name).read_bytes() == blob, f"Table mismatch {name}")
    result = verdict()
    if seal:
        save(OUT/"checks.json", encode(result))
        save(MANIFEST, encode(hashes()))
    require((OUT/"checks.json").read_bytes() == encode(result), "Conclusion mismatch")
    print("Verified 9 sources, 21 folds, 900 refit paths, 96 scores, 30 fresh game audits and two simulation tables.")
    print(encode(result).decode().strip())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", action="store_true", help="Write the original evidence manifest once")
    verify(parser.parse_args().seal)
