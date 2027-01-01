"""Rebuild all public summaries offline with Python 3.13 and its standard library."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.loom257 import ledger as l, native, proof, tables, trace
from research.loom257.ledger import OUT, require, hash_file, save, encode

MANIFEST = OUT/"manifest.json"
STAMP = "dbea1a66bb1ace8ce6d06a1a826089a0c9d11304ef5a641d0d09777e129664a5"
LOCK = "44bb38894ca7aff7d2979f6147444f19fb5630cb48693849a8657affd4624590"
NATIVE = "008721b327afc336f9f45a9f06b85c304f8b84867f3925e8e508f2d8178ed51a"
NATIVE_LOCK = "f93ca55812a3ac9c2948ee8b1ac4f9b0bee77c1d7c6452a8ea924af289157f74"


def hashes():
    files = [ROOT/"research/257.md", ROOT/"output/pdf/LoomBoost.pdf",
             ROOT/"research/gate252/checks.md", ROOT/"research/gate252/arena.md",
             ROOT/"research/energy255/tables.py", ROOT/"research/shift239/paper.py"]
    files.extend((ROOT/"src/boostpaths/loom_paths").glob("*.py"))
    files.extend((ROOT/"tests").glob("test_loom257*.py"))
    files.extend(p for p in (ROOT/"research/loom257").iterdir() if p.suffix in (".py", ".md"))
    files.extend(p for p in OUT.iterdir() if p.is_file() and p != MANIFEST)
    return {f.relative_to(ROOT).as_posix(): hash_file(f) for f in files}


def verdict():
    def rows(name):
        with (OUT/name).open(encoding="utf-8", newline="") as src:
            return list(csv.DictReader(src))
    modes = {r["method"]: r for r in rows("summary.csv") if r["rule"] == "mean"}
    pairs = {r["rival"]: r for r in rows("paired.csv") if r["rule"] == "mean"}
    primary, results = modes["loom"], {}
    for m in tables.RIVALS:
        r = pairs[m]
        results[m] = dict(loss=float(r["delta"]) < 0 and int(r["wins"]) > 9
                          and float(r["holm4"]) <= .05)
        if m in l.LIBS:
            results[m].update(mass90=float(primary["mass90"]) <= float(modes[m]["mass90"]),
                              fixed10=float(primary["fixed10"]) >= float(modes[m]["fixed10"]))
    effects = {(r["cohort"], r["contrast"]): float(r["delta"]) for r in rows("sensitivity.csv")}
    mechanism = {m: all(effects[k, "loss_loom_"+m] < 0 for k in ("pairs", "pairs_ex_amazon"))
                 for m in ("solo", "detached")}
    return dict(criteria=results, joint=all(all(v.values()) for v in results.values()),
                mechanism=mechanism)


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
    require(sum(len(ps) for v in doc["grid"].values() for g in v for ps in g.values()) == 2916,
            "Trajectory count")
    for name, blob in tables.build().items():
        require((OUT/name).read_bytes() == blob, f"Changed table {name}")
    receipt = dict(evaluations=hash_file(l.FITS), jobs=486, plan=STAMP, lock=LOCK)
    require((OUT/"replay.json").read_bytes() == encode(receipt), "Main replay")
    results = {**verdict(), "proof": proof.check(),
               "main_evaluations": hash_file(l.FITS),
               "trace": trace.verify(), "native_evaluations": hash_file(native.FITS)}
    if seal:
        save(OUT/"checks.json", encode(results))
        save(MANIFEST, encode(hashes()))
    require((OUT/"checks.json").read_bytes() == encode(results), "Conclusion or math check")
    print("Verified 18 tasks, 54 folds, 2916 common paths, 324 native paths and 324 trace refits")
    print(encode(results).decode().strip())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", action="store_true", help="Record a new, write-once manifest")
    verify(parser.parse_args().seal)
