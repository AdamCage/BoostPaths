"""Offline release checks. No external data or third-party packages required."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.carte258 import ledger as l, tables
from research.carte258.ledger import require, hash_file, save, encode, OUT

STAMP = "31c3eb5e1ecd83dc586896b0db448be6970fb72afc9955f7274badbb68e47701"
LOCK = "01631946b76690342055007380b299438561b472184e263aaddfaf451d0c6ca6"
MANIFEST = OUT/"manifest.json"


def hashes():
    files = [ROOT/"research/258.md", ROOT/"output/pdf/LoomTransfer.pdf",
             ROOT/"research/shift239/paper.py", ROOT/"research/257.md"]
    files.extend((ROOT/"tests").glob("test_carte258*.py"))
    files.extend(p for p in (ROOT/"research/carte258").iterdir() if p.suffix in (".py", ".md"))
    files.extend(p for p in OUT.iterdir() if p.is_file() and p != MANIFEST)
    return {f.relative_to(ROOT).as_posix(): hash_file(f) for f in files}


def cohort(doc):
    records = json.loads(l.SOURCES.read_bytes())["sources"]
    require(tuple(records) == l.TASKS and sum(v["n"] for v in records.values()) == 94428, "Sources")
    for t, record in records.items():
        folds = doc["meta"][t]
        for col in ("n", "groups", "positive"):
            require(all(sum(row[col]) == record[col] for row in folds)
                    and sum(row[col][2] for row in folds) == record[col], "Partition totals")
        require(len(set(h for row in folds for h in row["row_hash"])) == 9, "Reused roles")
        for j, info in enumerate(folds):
            require(all(info["overlap32"][part] == [0, 0] for part in ("train_valid", "train_test")),
                    "Train collision")
            grid = doc["grid"][t][j]
            require(set(grid) == set(l.MODES) and all(len(ps) == 6 for ps in grid.values()), "Methods")
            for m in l.LIBS:
                require(grid[m] == grid["rank_"+m], "Rank settings")
            for i, p in enumerate(grid["loom"]):
                require(p["random_state"] == 257011+i and p["coupled"] and p["max_pairs"] == 18
                        and not p["pair_targets"] and p["strength"] == .2
                        and grid["solo"][i] == dict(p, max_pairs=0)
                        and grid["targets"][i] == dict(p, pair_targets=True)
                        and grid["detached"][i] == dict(p, coupled=False), "Frozen model")


def rows(name):
    with (OUT/name).open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))



def shift():
    """Check selected pairs and partitions without accessing raw profiles."""
    fits = l.read(l.FITS)
    doc = l.plan()
    items = rows("shift.csv")
    require(len(items) == 81, "Shift coverage")
    cursor = 0
    for task, folds in doc["meta"].items():
        for j, info in enumerate(folds):
            traces = fits[task, j, "loom"]["structure"]
            pairs = traces[0]["pairs"]
            require(all(tr["pairs"] == pairs for tr in traces), "Screening drift")
            for rank, (i, k) in enumerate(pairs, 1):
                r = items[cursor]
                cursor += 1
                require(r["task"] == task and int(r["fold"]) == j and int(r["rank"]) == rank
                        and [r["left"], r["right"]] == [info["fields"][b] for b in (i, k)],
                        "Screened fields")
                n = int(r["test_rows"])
                known = int(r["test_both_known_rows"])
                new = int(r["test_new_combo_rows"])
                require(n == info["n"][2] and int(r["train_rows"]) == info["n"][0]
                        and 0 <= new <= known <= n and known > 0
                        and new/known == float(r["test_new_given_known"])
                        and new/n == float(r["test_new_combo"])
                        and (n-known)/n == float(r["test_unknown_either"])
                        and (known-new)/n == float(r["test_supported"])
                        and float(r["test_supported"])-float(r["train_supported"])
                        == float(r["support_change"]), "Support partition")
    require(cursor == len(items), "Unexpected extra pair")
    return cursor


def verdict():
    modes = {r["method"]: r for r in rows("summary.csv") if r["rule"] == "mean"}
    pairs = {r["rival"]: r for r in rows("paired.csv") if r["rule"] == "mean"}
    primary = modes["loom"]
    criteria = {}
    for m in l.LIBS:
        row = pairs[m]
        criteria[m] = dict(lower=float(row["delta"]) < 0, majority=int(row["wins"]) >= 3,
                           holm=float(row["holm3"]) <= .05,
                           mass90=float(primary["mass90"]) <= float(modes[m]["mass90"]),
                           fixed10=float(primary["fixed10"]) >= float(modes[m]["fixed10"]))
    folds = rows("folds.csv")
    descriptive = all(v["lower"] and v["majority"] for v in criteria.values())
    joint = all(all(v.values()) for v in criteria.values())
    return dict(criteria=criteria, joint=joint, descriptive_accuracy=descriptive,
                max_exhaustive=max(float(r["cross"]) for r in folds if r["method"] == "loom"),
                max_error=max(float(r["error"]) for r in folds),
                levels=sum(int(r["levels"]) for r in rows("mechanism.csv")),
                uses=sum(int(r["uses"]) for r in rows("mechanism.csv")))


def verify(seal=False):
    require(hash_file(l.PLAN) == STAMP and hash_file(l.LOCK) == LOCK, "Lock hashes")
    if not seal:
        require(encode(hashes()) == MANIFEST.read_bytes(), "Manifest mismatch")
    cohort(l.plan())
    for name, blob in tables.build().items():
        require((OUT/name).read_bytes() == blob, f"Changed table {name}")
    receipt = dict(evaluations=hash_file(l.FITS), jobs=150, plan=STAMP, lock=LOCK)
    require((OUT/"replay.json").read_bytes() == encode(receipt), "Replay record")
    checks = dict(**verdict(), **receipt, screened_pairs=shift())
    if seal:
        save(OUT/"checks.json", encode(checks))
        save(MANIFEST, encode(hashes()))
    require((OUT/"checks.json").read_bytes() == encode(checks), "Conclusion")
    print("Verified 5 tasks, 15 folds, 900 paths, 150 evaluation records.")
    print(encode(checks).decode().strip())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", action="store_true", help="Create a new write-once manifest")
    verify(parser.parse_args().seal)
