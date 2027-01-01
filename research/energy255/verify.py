"""Rebuild all public summaries offline with Python 3.13 and its standard library."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.energy255 import demo, ledger as l, native, proof, tables, transfer
from research.energy255.ledger import OUT, require, hash_file, save, encode

MANIFEST = OUT/"manifest.json"
STAMP = "e3433255d126b0e488db57c069895da87b2e98027a9464cadec9a99eb00f4c55"
LOCK = "7493f4aef38558d2783b4dc8b96c9803ecd31ffb72a0f50ec6e90a7230363d59"
NATIVE = "1a44ef5b939f21be87c7412bf57de86cb626863e7245dd9f1633cd452522dcd5"
NATIVE_LOCK = "5f3de93d2e19c30ce3aaacf0b4f3463bd52ecd11b81d438fca497ff4034439b0"


def hashes():
    files = [ROOT/"research/255.md", ROOT/"output/pdf/EnergyBoost.pdf",
             ROOT/"research/gate252/history.py", ROOT/"research/gate252/arena.md",
             ROOT/"research/shift239/paper.py"]
    files.extend((ROOT/"src/boostpaths/energy_paths").glob("*.py"))
    files.extend((ROOT/"tests").glob("test_energy255*.py"))
    files.extend(p for p in (ROOT/"research/energy255").iterdir() if p.suffix in (".py", ".md"))
    files.extend(p for p in OUT.iterdir() if p.is_file() and p != MANIFEST)
    return {f.relative_to(ROOT).as_posix(): hash_file(f) for f in files}


def verdict():
    def rows(name):
        with (OUT/name).open(encoding="utf-8", newline="") as src:
            return [r for r in csv.DictReader(src) if r["rule"] == "mean"]
    modes = {r["method"]: r for r in rows("summary.csv")}
    pairs = {r["rival"]: r for r in rows("paired.csv")}
    primary = modes["energy"]
    results = {}
    for m in l.LIBS:
        r = pairs[m]
        results[m] = dict(loss=float(r["delta"]) < 0 and int(r["wins"]) > 9
                          and float(r["holm3"]) <= .05,
                          mass90=float(primary["mass90"]) <= float(modes[m]["mass90"]),
                          fixed10=float(primary["fixed10"]) >= float(modes[m]["fixed10"]))
    r = pairs["subspace"]
    return dict(criteria=results, joint=all(all(v.values()) for v in results.values()),
                penalty=float(r["delta"]) < 0 and float(r["p"]) <= .05)


def verify(seal=False):
    require(hash_file(l.PLAN) == STAMP and hash_file(l.LOCK) == LOCK
            and hash_file(native.PLAN) == NATIVE and hash_file(native.LOCK) == NATIVE_LOCK,
            "Frozen settings")
    if not seal:
        require(encode(hashes()) == MANIFEST.read_bytes(), "Manifest mismatch")
    require(native.REPLAY.is_file() and native.verify()["paths"] == 324, "Native sensitivity")
    doc = l.plan()
    sensitivity = json.loads(native.PLAN.read_bytes())
    for t, folds in doc["grid"].items():
        for j, models in enumerate(folds):
            cats = sensitivity["cats"][t]
            grid = [dict(p, cat_features=cats) if cats else p for p in models["catboost"]]
            require(grid == sensitivity["grid"][t][j]["catboost"], "Mismatched CatBoost settings")
    require(sum(len(ps) for v in doc["grid"].values() for g in v for ps in g.values()) == 1836,
            "Trajectory count")
    for name, blob in tables.build().items():
        require((OUT/name).read_bytes() == blob, f"Changed table {name}")
    require((OUT/"Review.html").read_text(encoding="utf-8") == demo.render(), "Viewer changed")
    require(len(transfer.verify()) == 234, "Transfer")
    results = {**verdict(), "proof": proof.check(), "main_evaluations": hash_file(l.FITS),
               "transfer": hash_file(transfer.FILE), "native_evaluations": hash_file(native.FITS)}
    if seal:
        save(OUT/"checks.json", encode(results))
        save(MANIFEST, encode(hashes()))
    require((OUT/"checks.json").read_bytes() == encode(results), "Conclusion or math check")
    print("Verified 18 tasks, 54 folds, 1836 numeric paths, 324 native paths and 234 archived splits")
    print(encode(results).decode().strip())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", action="store_true", help="Record a new, write-once manifest")
    verify(parser.parse_args().seal)
