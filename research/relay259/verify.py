"""Rebuild the study 259 evidence with Python 3.13 and its standard library."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.relay259 import common as c, refit, report, tables
from research.relay259.common import OUT, encode, hash_file, require, save

MANIFEST = OUT/"manifest.json"
STAMP = "b4c747a432a780c1d0ca803269ec8d641a429cc4f6b7a6dc6bdb1266b1ccebed"
LOCKS = dict(libraries="6ae411b1f307f557b350c17f07f6de2c0b42edd06f05f0ef824385be18a46d89",
             sieve="8d9218b471a6d59cc7fec4d45dd65f9ad3bd3bcf9eb9725cc0c1cfdc5d09ad1f")


def hashes():
    files = [ROOT/"research/259.md", ROOT/"output/pdf/SieveBoost.pdf",
             ROOT/"research/shift239/paper.py", ROOT/"results/257/protocol.json",
             ROOT/"results/258/evaluations.jsonl"]
    files.extend((ROOT/"tests").glob("test_*259*.py"))
    files.extend((ROOT/"src/boostpaths/sieve_paths").glob("*.py"))
    files.extend(p for p in (ROOT/"research/relay259").iterdir() if p.suffix in (".py", ".md"))
    files.extend(p for p in OUT.iterdir() if p.is_file() and p != MANIFEST)
    return {f.relative_to(ROOT).as_posix(): hash_file(f) for f in files}


def cohort():
    primary, libs = c.plan("sieve"), c.plan("libraries")
    source = json.loads(c.SOURCES.read_bytes())
    require(hash_file(c.SOURCES) == "c3b4a52ed88e634fc74aa31374dfc73f78e6905bcebd6bee3ffbff5c8f0f0822",
            "Source snapshot")
    require(primary["modes"] == list(c.CORE) and libs["modes"] == list(c.LIBS), "Roster")
    total = sum(v["n"][2] for group in source["meta"].values() for v in group)
    require(total == 331189 and len(c.keys(primary)) == 345 and len(c.keys(libs)) == 207, "Counts")
    for t, folds in source["meta"].items():
        for j, info in enumerate(folds):
            require(info["groups_x"] == list(range(info["width"]))
                    and len(info["levels"]) == len(info["cats"])
                    and info["overlap32"]["train_valid"] == info["overlap32"]["train_test"] == [0, 0],
                    "Roles")
            grid = primary["grid"][t][j]
            for i, p in enumerate(grid["sieve"]):
                require(p["policy"] == "sieve" and p["alpha"] == .1 and p["max_pairs"] == 18
                        and p["random_state"] == 257011+i and grid["main"][i] == dict(p, policy="main")
                        and grid["loose"][i] == dict(p, policy="loose"), "Control settings")
                prior = {k: v for k, v in p.items() if k not in ("alpha", "policy")}
                require(grid["loom"][i] == dict(prior, pair_targets=False, coupled=True)
                        and grid["solo"][i] == dict(grid["loom"][i], max_pairs=0), "Old settings")


def rows(name):
    with (OUT/name).open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def simulation():
    plan = hash_file("research/relay259/simulation.md")
    require(plan == "9566ca15fd5f8db9869a200b14e75b3754022eeb8b9d74f76a660ddfc2d7222a", "Synthetic plan")
    data = rows("simulation.csv")
    require(len(data) == 8 and {(v["scenario"], v["method"]) for v in data} ==
            {(a, m) for a in ("null", "alternative") for m in ("sieve", "hoeffding", "loose", "rows")},
            "Synthetic design")
    for v in data:
        require(int(v["repeats"]) == 640 and v["plan_sha256"] == plan, "Simulation lock")
        for key in ("active", "harm", "overclaim", "missed"):
            require(0 <= int(v[key]) <= 640 and int(v[key])/640 == float(v[key+"_rate"]), "Event rate")
        require(int(v["harm"]) <= int(v["overclaim"]) <= int(v["missed"])
                and abs(float(v["mean_gain"])/8448-float(v["gain_per_row"])) < 1.e-12
                and float(v["gain_per_row"]) <= float(v["oracle_per_row"])+1.e-10, "Simulation gain")


def results():
    summary = {r["method"]: r for r in rows("summary.csv") if r["panel"] == "all" and r["rule"] == "mean"}
    pairs = {r["rival"]: r for r in rows("paired.csv") if r["panel"] == "all" and r["rule"] == "mean"}
    s = summary["sieve"]
    verdict = {}
    for m in c.LIBS:
        row = pairs[m]
        verdict[m] = dict(lower=float(row["delta"]) < 0, majority=int(row["wins"]) >= 12,
                          holm=float(row["holm3"]) <= .05,
                          mass90=float(s["mass90"]) <= float(summary[m]["mass90"]),
                          fixed10=float(s["fixed10"]) >= float(summary[m]["fixed10"]))
    games = [v for v in rows("games.csv") if v["method"] == "sieve"]
    deployed = [r for r in rows("gates.csv") if r["method"] == "sieve" and r["deployed"] == "1"]
    return dict(criteria=verdict, joint=all(all(v.values()) for v in verdict.values()),
                max_cross=max(float(g["cross"]) for g in games if g["kind"] == "exact"),
                max_gap=max(float(r["gap"]) for r in deployed),
                deployed=sum(int(r["active"]) > 0 for r in deployed),
                direct=sum(int(r["direct"]) for r in deployed), support=sum(int(r["support"]) for r in deployed))


def verify(seal=False):
    if not seal:
        require(encode(hashes()) == MANIFEST.read_bytes(), "Manifest mismatch")
    cohort()
    simulation()
    path = OUT/"evaluation_protocol.json"
    frozen = json.loads(path.read_bytes())
    require(hash_file(path) == STAMP and all(hash_file(f"research/relay259/{k}.py") == v
            for k, v in frozen["files"].items()), "Evaluation protocol")
    require(encode(refit.receipt()) == refit.OUT.read_bytes(), "Library refit")
    for arm, lock in LOCKS.items():
        require(lock == hash_file(c.location(arm, "decisions.json")) == frozen[arm], "Selection")
        receipt = dict(evaluations=hash_file(c.location(arm, "evaluations.jsonl")),
                       jobs=len(c.keys(c.plan(arm))), plan=STAMP, lock=lock)
        require(encode(receipt) == c.location(arm, "replay.json").read_bytes(), "Replay")
    source = Path(tables.__file__).read_text(encoding="utf-8").split("def build():", 1)[1]
    fixed = Path(report.__file__).read_text(encoding="utf-8").split("def build():", 1)[1]
    require(source.count("loose=sum(") == 1 and source.replace("loose=sum(", "loose_deployed=sum(") == fixed,
            "Unexpected change to aggregation")
    for name, blob in report.build().items():
        require((OUT/name).read_bytes() == blob, f"Changed table {name}")
    checks = results()
    if seal:
        save(OUT/"checks.json", encode(checks))
        save(MANIFEST, encode(hashes()))
    require((OUT/"checks.json").read_bytes() == encode(checks), "Conclusion")
    print("Verified 23 tasks, 69 folds, 3312 validation paths and 552 evaluation records.")
    print(encode(checks).decode().strip())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", action="store_true", help="Create a new write-once manifest")
    verify(parser.parse_args().seal)
