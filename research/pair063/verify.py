"""Verify the frozen 063 files and the two primary contrasts, offline with stdlib."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "results" / "063"


def digest(path):
    if path.suffix == ".gz":
        data = gzip.decompress(path.read_bytes())
    else:
        data = path.read_bytes()
    if path.suffix != ".png":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def sources():
    files = {
        f
        for f in HERE.iterdir()
        if f.is_file() and f.suffix in {".py", ".md", ".csv", ".gz", ".png"}
    }
    files.update(
        ROOT / s
        for s in (
            "research/063.md",
            "research/protocols/063.md",
            "research/review-061/reader.py",
            "research/review-061/roadmap.md",
            "tests/test_pairboost.py",
            "tests/test_pair_replay.py",
            "src/boostpaths/pair_kernel.py",
            "src/boostpaths/pairboost.py",
            "results/062/manifest.json",
            "research/gate062/dev_controls.py",
            "research/gate062/local_steps.py",
            "research/gate062/dev_cat.csv",
            "research/gate062/dev_time.csv",
            "research/maxbias/study.py",
            "research/maxbias/competitors.py",
            "research/maxbias/pfn.csv",
            "research/maxbias/competitors.csv",
            "research/maxbias/new.csv",
            "env/regularization/uv.lock",
            "results/061/manifest.json",
        )
    )
    files.update(
        ROOT / "src" / "boostpaths" / (name + ".py")
        for name in (
            "direction",
            "direction_calibration",
            "direction_kernel",
            "symmetric",
            "symmetric_kernel",
            "search",
            "search_kernel",
            "maxbias",
            "maxbias_kernel",
        )
    )
    return dict(sorted((p.relative_to(ROOT).as_posix(), digest(p)) for p in files))


def primary():
    with (HERE / "effects.csv").open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = [r for r in reader if r["primary"] == "True"]
    assert len(rows) == 2 and {r["other"] for r in rows} == {"Gate", "CatCVx3"}
    scores = {}
    for name in ("real", "bench"):
        with (HERE / (name + ".csv")).open("r", encoding="utf-8", newline="") as stream:
            for obs in csv.DictReader(stream):
                if obs["panel"] != "dev" or obs["model"] not in (
                    ("PairGate", "Gate") if name == "real" else ("CatCVx3",)
                ):
                    continue
                key = (obs["task"], obs["model"])
                by_repeat = scores.setdefault(key, {})
                assert obs["repeat"] not in by_repeat
                by_repeat[obs["repeat"]] = float(obs["loss"])
    assert len(scores) == 126 and all(
        set(x) == {"0", "1", "2", "3"} for x in scores.values()
    )
    for r in rows:
        assert (r["series"], r["panel"], r["target"], r["metric"], int(r["n"])) == (
            "real",
            "dev",
            "PairGate",
            "loss",
            42,
        )
        assert abs(float(r["level"]) - 0.975) < 1.0e-12
        diff = [
            statistics.mean(z.values())
            - statistics.mean(scores[task, r["other"]].values())
            for (task, model), z in scores.items()
            if model == "PairGate"
        ]
        assert abs(statistics.mean(diff) - float(r["estimate"])) < 1e-12
        assert sum(x < -1e-12 for x in diff) == int(r["wins"])
        assert sum(x > 0.01 for x in diff) == int(r["large_losses"])
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=reader.fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def main(build):
    effects = primary()
    manifest = {
        "study": "063",
        "base": "062eb8c9df727ad5f7f4643dbc7d24247ebd6deb",
        "scope": "42 and 12 previously seen development tasks, separate series. Synthetic mechanisms, computational studies and exploratory extensions.",
        "target": "PairGate minus Gate and CatCVx3 at B=128, 42 tasks, calibrated Log Loss and 97.5% paired t intervals.",
        "plan": "research/protocols/063.md",
        "hashing": "SHA-256 of PNG bytes or LF-normalized text, after gzip decompression where applicable",
        "files": sources(),
        "effects.csv": hashlib.sha256(effects.encode()).hexdigest(),
    }
    index = OUT / "manifest.json"
    dest = OUT / "effects.csv"
    if build:
        OUT.mkdir(exist_ok=True, parents=True)
        index.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        dest.write_text(effects, encoding="utf-8", newline="\n")
    stored = json.loads(index.read_text(encoding="utf-8"))
    if stored != manifest:
        names = stored["files"].keys() | manifest["files"].keys()
        changed = sorted(
            k for k in names if stored["files"].get(k) != manifest["files"].get(k)
        )
        raise ValueError(f"063 manifest mismatch: {changed}")
    if dest.read_text(encoding="utf-8") != effects:
        raise ValueError("Primary contrasts differ")
    print("063 verified", len(manifest["files"]), "files, two primary contrasts")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    main(parser.parse_args().build)
