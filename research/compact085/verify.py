"""Offline checks for CompactBoost, using only the Python standard library."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
import re
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
MANIFEST = RESULTS / "095" / "manifest.json"
SOURCES = ("compact085", "components086", "compact087", "holdout088", "threshold089",
           "search090", "usage090", "recovery091", "large092", "compact093", "full094", "matched095")
LIBS = ("catboost", "lightgbm", "xgboost")


def hashes():
    paths = [ROOT / "src/boostpaths" / filename for filename in
             ("compact.py", "compact_kernel.py", "compact_six.py")]
    paths.append(RESULTS / "084/manifest.json")
    for folder in SOURCES:
        paths.extend(p for p in (ROOT / "research" / folder).iterdir() if p.suffix in (".py", ".md"))
    for number in range(85, 96):
        paths.append(ROOT / f"research/{number:03}.md")
        paths.extend(p for p in (RESULTS / f"{number:03}").iterdir()
                     if p != MANIFEST and p.suffix in (".json", ".jsonl", ".csv", ".html", ".gz"))
        paths.extend((ROOT / "tests").glob(f"test_*{number:03}*.py"))
    paths.append(ROOT / "tests/test_compact_six.py")
    out = {}
    for p in sorted(paths):
        raw = p.read_bytes()
        if p.suffix in (".py", ".md", ".html", ".jsonl"):
            raw = raw.replace(b"\r\n", b"\n")
        out[p.relative_to(ROOT).as_posix()] = sha256(raw).hexdigest()
    return out


def require(test, message):
    if not test:
        raise ValueError(message)


def close(x, y):
    require(isclose(float(x), float(y), abs_tol=1e-10, rel_tol=1e-10), (x, y))


def table(path, count):
    with (RESULTS/path).open(encoding="utf-8-sig", newline="") as src:
        rows = list(csv.DictReader(src))
    require(len(rows) == count, (path, len(rows), count))
    return rows


def journal(tag, count, compressed=True):
    path = RESULTS/tag/("runs.jsonl.gz" if compressed else "runs.jsonl")
    with (gzip.open(path, "rt", encoding="utf-8") if compressed else path.open(encoding="utf-8")) as f:
        rows = list(map(json.loads, f))
    require(len(rows) == count, (tag, len(rows)))
    return rows


def check_amendment(tag, folder, filename, key):
    """Reconstruct the original script from the published unified diff and verify both hashes."""
    reg = json.loads((RESULTS/tag/"protocol.json").read_bytes())
    fix = json.loads((RESULTS/tag/filename).read_bytes())
    updated = (ROOT/"research"/folder/"run.py").read_bytes().replace(b"\r\n", b"\n")
    require(sha256(updated).hexdigest() == fix["after"], "Changed reporting fix")
    lines = updated.decode("utf-8").splitlines()
    before, cursor = [], 0
    for row in fix["diff"][2:]:
        if row.startswith("@@"):
            header = re.match(r"@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@", row)
            require(header is not None, "Malformed amendment")
            position = int(header[2])-1
            before.extend(lines[cursor:position])
            require(len(before) == int(header[1])-1, "Hunk location differs")
            cursor = position
            continue
        if row[0] in " +":
            require(row[1:] == lines[cursor], "Amendment differs")
            cursor += 1
        if row[0] in " -":
            before.append(row[1:])
    before.extend(lines[cursor:])
    original = ("\n".join(before)+"\n").encode()
    require(sha256(original).hexdigest() == reg[key] == fix["before"], "Original SHA-256 differs")


def check_pilot():
    values = defaultdict(list)
    for name, count in (("tuning", 10), ("follow", 8), ("threshold", 6)):
        for row in table("085/"+name+".csv", 53*count):
            values[row["model"]].append(float(row["logloss"]))
    require(len(values) == 24 and set(map(len, values.values())) == {53}, "Missing pilot arm")
    require(min(values, key=lambda k: mean(values[k])) == "move_decay", "Different winner")
    data = journal("086", 1638)
    counts = Counter((r["panel"], r["task"], r["seed"], r["data_hash"], r["validation"]) for r in data)
    require(len(counts) == 234 and set(counts.values()) == {7}, "Unpaired component fits")
    tasks = table("086/tasks.csv", 78*12)
    means = {r["model"]: r for r in table("086/effects.csv", 60) if r["group"] == "both"}
    for m, row in means.items():
        close(row["logloss"], mean(float(t["logloss"]) for t in tasks if t["model"] == m))


def check_external():
    rows = journal("088", 540)
    counts = Counter((r["task"], r["seed"], r["data_hash"], r["attempts"][0]["split_hash"]) for r in rows)
    require(len(counts) == 90 and set(counts.values()) == {6}, "Different 088 assignments")
    require(sum(len(r["attempts"]) for r in rows) == 2668 and sum(r["members"] for r in rows) == 2587,
            "Incomplete attempt ledger")
    first = {(r["task"], r["seed"], r["model"]): r for r in rows}
    require(len(first) == len(rows), "Duplicate first fit")
    expanded = journal("090", 450)
    scores = defaultdict(list)
    for r in expanded:
        ref = first[r["task"], r["seed"], r["model"]]
        a = ref["attempts"][0]
        require(r["data_hash"] == ref["data_hash"] and r["first"] == ref["first"]
                and r["split_hash"] == a["split_hash"] and r["prior_raw_hash"] == a["raw_hash"]
                and r["prior_weights"] == a["weights"] and r["rounds"][:2] == a["rounds"],
                "090 did not reproduce 088")
        scores[r["task"], r["model"]].append(r["logloss"])
    require(len(scores) == 150 and set(map(len, scores.values())) == {3}, "Wrong 090 split counts")
    for r in table("090/tasks.csv", 150):
        close(mean(scores[r["task"], r["model"]]), r["six"])
    panels = {"first": rows, "ensemble": rows, "six": expanded}
    for stage, source in panels.items():
        panel = defaultdict(list)
        for r in source:
            x = r if stage == "six" else r[stage]
            require(isfinite(x["logloss"]) and len(x["pred_hash"]) == 64, "Bad score")
            panel[r["task"], r["model"]].append(x["logloss"])
        idx = sorted(set(k[0] for k in panel))
        if stage == "six":
            effects = {r["reference"]: r for r in table("090/effects.csv", 17) if r["scheme"] == "6v6"}
        else:
            effects = {r["model"]: r for r in table("088/effects.csv", 12) if r["stage"] == stage}
        for m in LIBS:
            loss = [mean(panel[t, "compact"]) - mean(panel[t, m]) for t in idx]
            r = effects[m]
            close(r["delta"], mean(loss))
            close(r["wins"], sum(d < -1e-12 for d in loss))
            close(r["loo_high"], (sum(loss)-min(loss))/(len(loss)-1))
            require((float(r["high"]) < 0) == (stage == "six" or (stage == "first" and m == "lightgbm")),
                    "Different interval conclusion")
    table("090/sensitivity.csv", 54)


def check_extra():
    for tag, count, passed in (("087", 15, 5), ("093", 18, 6)):
        journal(tag, 40)
        rows = table(tag+"/effects.csv", count)
        selected = [r for r in rows if r["competitor"] in LIBS]
        require(len(selected) == 9 and sum(float(r["upper"]) < .03 for r in selected) == passed,
                f"Different {tag} explanation results")
    errors = [float(r["error"]) for r in table("093/coalitions.csv", 80) if r["error"]]
    require(len(errors) == 48 and max(errors) < 3e-14, "Attribution error")
    table("089/screen.csv", 3840)
    table("089/laws.csv", 128)
    table("091/runs.csv", 4608)
    summary = table("091/recovery.csv", 18)
    require([int(r["recovered"]) for r in summary if r["k"] == "4" and r["n"] == "512"]
            == [114, 232], "Threshold experiment mismatch")
    large = journal("092", 20, False)
    counts = Counter((r["task"], r["data_hash"], r["split_hash"]) for r in large)
    require(len(counts) == 4 and set(counts.values()) == {5}, "Unequal large splits")
    reference = {r["task"]: r["six"] for r in large if r["model"] == "compact"}
    for r in journal("094", 16, False):
        if r["variant"] == "base":
            require(all(r[k] == v for k, v in reference[r["task"]].items()), "094 reference mismatch")
    require(sum(int(r["n_train"])+int(r["n_test"]) for r in table("092/tasks.csv", 20)
                if r["model"] == "compact") == 376523, "Wrong cohort size")
    journal("095", 120)
    rows = table("095/effects.csv", 9)
    require(len({(r["metric"], r["competitor"]) for r in rows}) == 9
            and all(r["complete"] == "True" for r in rows)
            and sum(float(r["upper"]) < .03 for r in rows) == 4, "Matched explanation mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="Create the integrity index once")
    args = parser.parse_args()
    check_amendment("086", "components086", "source-fix.json", "run.py")
    check_amendment("094", "full094", "report-fix.json", "full094/run.py")
    check_pilot()
    check_external()
    check_extra()
    current = hashes()
    if args.record:
        with MANIFEST.open("xb") as file:
            file.write((json.dumps(current, sort_keys=True, indent=2)+"\n").encode())
    saved = json.loads(MANIFEST.read_bytes())
    changed = [p for p in set(current) | set(saved) if current.get(p) != saved.get(p)]
    require(not changed, sorted(changed))
    print(f"Verified {len(current)} files, paired runs, pilot winner, external scores and explanation checks.")


if __name__ == "__main__":
    main()
