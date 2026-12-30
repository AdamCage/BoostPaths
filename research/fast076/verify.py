"""Standard-library integrity and pairing checks for experiments 076 to 084."""
import argparse
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "results/084/manifest.json"
FOLDERS = ("fast076", "ablation077", "validation078", "explain079", "scale080",
           "shap081", "predict082", "search083", "recovery084")


def hashes():
    files = [ROOT / f"src/boostpaths/{m}.py" for m in
             ("pulse", "pulse_kernel", "compiled", "shapley")]
    files.append(ROOT / "results/075/manifest.json")
    for n, folder in enumerate(FOLDERS, 76):
        files.append(ROOT / f"research/{n:03}.md")
        files.extend(p for p in (ROOT / "research" / folder).iterdir() if p.suffix in (".py", ".md"))
        files.extend(p for p in (ROOT / f"results/{n:03}").iterdir()
                     if p.is_file() and p != MANIFEST and p.suffix in (".json", ".gz", ".html", ".csv"))
    result = {}
    for path in sorted(files):
        blob = path.read_bytes()
        if path.suffix in (".md", ".py", ".html"):
            blob = blob.replace(b"\r\n", b"\n")
        result[path.relative_to(ROOT).as_posix()] = sha256(blob).hexdigest()
    return result


def read(name, size):
    with (ROOT / "results" / name).open(encoding="utf-8-sig", newline="") as src:
        rows = list(csv.DictReader(src))
    if len(rows) != size:
        raise ValueError(f"{name} expected {size} rows, observed {len(rows)}")
    return rows


def journal(tag):
    with gzip.open(ROOT / f"results/{tag}/runs.jsonl.gz", "rt") as src:
        return list(map(json.loads, src))


def close(a, b):
    if not isclose(float(a), float(b), abs_tol=1e-10, rel_tol=1e-10):
        raise ValueError((a, b))


def verify():
    tuning = read("076/tuning.csv", 477)
    scores = defaultdict(list)
    for r in tuning:
        scores[r["model"]].append(float(r["logloss"]))
    if min(scores, key=lambda m: mean(scores[m])) != "softbox":
        raise ValueError("Selected configuration mismatch")
    read("076/trial.csv", 480)
    previous = journal("072")
    for tag, size, groups, stages in (("077", 56, 13, ("transfer",)), ("078", 22, 5, ("first", "ensemble"))):
        rows = journal(tag)
        tasks = {r["task"] for r in rows}
        if len(tasks) != size or tasks.intersection(r["task"] for r in tuning):
            raise ValueError("Panel conflict")
        if tag == "077":
            rows += [r for r in previous if r["stage"] == "transfer" and r["task"] in tasks]
        if len(rows) != size*groups*3:
            raise ValueError(f"Bad run count {tag}")
        checks, seen = {}, set()
        for r in rows:
            key = r["task"], r["seed"]
            if checks.setdefault(key, r["data_hash"]) != r["data_hash"]:
                raise ValueError("Unpaired data")
            seen.add((*key, r["model"]))
        if len(seen) != len(rows) or len(checks) != 3*size:
            raise ValueError("Duplicate or incomplete pairs")
        for stage in stages:
            losses = defaultdict(lambda: defaultdict(list))
            for r in rows:
                metric = r if tag == "077" else r[stage]
                losses[r["model"]][r["task"]].append(metric["logloss"])
            for r in read(f"{tag}/effects.csv", groups*len(stages)):
                if r["stage"] != stage:
                    continue
                m = r["model"]
                if set(losses[m]) != tasks or any(len(v) != 3 for v in losses[m].values()):
                    raise ValueError("Missing opponent")
                close(mean(mean(v) for v in losses[m].values()), r["logloss"])
                if m != "pulse":
                    d = [mean(losses["pulse"][k])-mean(losses[m][k]) for k in tasks]
                    close(mean(d), r["delta"])
                    close(sum(v < -1e-12 for v in d), r["wins"])
    read("077/laws.csv", 512)
    read("079/tasks.csv", 100)
    read("079/retinopathy.csv", 2)
    read("080/runs.csv", 45)
    read("081/measurements.csv", 36)
    read("082/runs.csv", 108)
    six = journal("083")
    if len(six) != 936 or any(len(r["weights"]) != 6 for r in six):
        raise ValueError("Wrong expanded grid")
    read("084/screen.csv", 1280)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true", help="Create the manifest once")
    args = parser.parse_args()
    verify()
    files = hashes()
    if args.record:
        with MANIFEST.open("xb") as target:
            target.write((json.dumps(files, indent=2, sort_keys=True)+"\n").encode())
    saved = json.loads(MANIFEST.read_bytes())
    changed = [p for p in files.keys() | saved.keys() if files.get(p) != saved.get(p)]
    if changed:
        raise ValueError(f"Changed files {changed}")
    print(f"076-084: {len(files)} hashes verified. Paired log losses and wins agree.")
