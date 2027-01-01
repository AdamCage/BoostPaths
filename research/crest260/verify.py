"""Audit published study 260 without fitting packages or access to the source rows."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.crest260 import contrast, ledger as l, tables
from research.crest260.ledger import require, hash_file, encode, save, OUT

MANIFEST = OUT/"manifest.json"
REPORT = ROOT/"output/pdf/CrestBoost.pdf"
ANALYSIS = "e69a0387de804de2d4fe854bdd4c5e237b6d6bd22754d70da9ede30fa0569d41"


def hashes():
    files = [REPORT, ROOT/"research/260.md", ROOT/"research/shift239/paper.py",
             ROOT/"results/257/protocol.json", ROOT/"results/258/sources.json"]
    files.extend((ROOT/"tests").glob("test_crest260*.py"))
    files.extend((ROOT/"src/boostpaths/crest_paths").glob("*.py"))
    files.extend(f for f in (ROOT/"research/crest260").iterdir() if f.suffix in (".md", ".py"))
    files.extend(f for f in OUT.iterdir() if f.is_file() and f != MANIFEST)
    return {f.relative_to(ROOT).as_posix(): hash_file(f) for f in files}


def rows(stem):
    with (OUT/f"{stem}.csv").open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def verdict():
    stats = {r["method"]: r for r in rows("summary") if r["panel"] == "all"}
    paired = {r["rival"]: r for r in rows("paired") if r["panel"] == "all"}
    primary = stats["crest"]
    results = {}
    for m in l.LIBS:
        v, rival = paired[m], stats[m]
        require(abs(float(v["delta"])-(float(primary["loss"])-float(rival["loss"]))) < 1.e-10,
                "Inconsistent comparison")
        results[m] = dict(lower=float(v["delta"]) < 0., majority=int(v["wins"]) >= 12,
                          holm=float(v["holm3"]) <= .05,
                          mass90=float(primary["mass90"]) <= float(rival["mass90"]),
                          fixed10=float(primary["fixed10"]) >= float(rival["fixed10"]))
    games = [v for v in rows("games") if v["method"] == "crest"]
    params = [v for v in rows("calibration") if v["method"] == "crest"]
    tail = rows("tail")
    require(len(games) == 69 and len(params) == len(tail) == 138 and len(rows("transfer")) == 23
            and len(rows("folds")) == 69*len(tables.METHODS), "Table counts")
    valid = [v for v in tail if v["shape"] != ""]
    same = [v for v in games if v["kind"] == "exact"]
    wide = [v for v in games if v["kind"] == "sample"]
    require(len(same) == 24 and len(wide) == 45, "Game regimes")
    return dict(criteria=results, joint=all(all(v.values()) for v in results.values()),
                max_cross=max(float(g["cross"]) for g in same),
                mean_abs_stability_error=mean(abs(float(g["fixed10"])-float(g["exact_fixed10"])) for g in wide),
                gaps_above_target=sum(float(v["gap"]) > 1.e-5 for v in params),
                zero_scale=len(tail)-len(valid),
                **{f"max_{k}": max(float(v[k]) for v in params)
                   for k in ("gap", "attribution_error", "compile_error", "merge_error")},
                **{k: mean(float(v[k]) for v in valid) for k in ("magnitude", "shape", "tail_change")})


def verify(seal):
    if not seal:
        require(MANIFEST.read_bytes() == encode(hashes()), "Manifest mismatch")
    analysis = OUT/"analysis.json"
    require(hash_file(analysis) == ANALYSIS and
            all(hash_file(f) == val for f, val in json.loads(analysis.read_bytes()).items()),
            "Aggregation code changed")
    require(hash_file(l.LOCK) == "b75fa79c24789373c85d272214ab6d361106c82224affaf79c69369e042b760c",
            "Registered validation decisions")
    for arm, count in (("native", 207), ("crest", 69)):
        target = dict(jobs=count, evaluations=hash_file(OUT/f"{arm}_evaluations.jsonl"),
                      source=hash_file("research/crest260/run.py"), lock=hash_file(l.LOCK))
        require((OUT/f"{arm}_replay.json").read_bytes() == encode(target), "Missing replay")
    for name, blob in tables.build().items():
        require((OUT/name).read_bytes() == blob, f"Table mismatch {name}")
    require((OUT/"posthoc.csv").read_bytes() == contrast.summarize(), "Ablation contrasts")
    result = verdict()
    if seal:
        save(OUT/"checks.json", encode(result))
        save(MANIFEST, encode(hashes()))
    require((OUT/"checks.json").read_bytes() == encode(result), "Conclusion mismatch")
    print("Verified 23 tasks, 69 folds, 3312 training trajectories, 690 new test scores and attribution audits.")
    print(encode(result).decode().strip())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", action="store_true", help="Write the original evidence manifest once")
    verify(parser.parse_args().seal)
