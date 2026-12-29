"""Verify the frozen 064 files and budget-constrained contrasts, offline with stdlib."""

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
OUT = ROOT / "results" / "064"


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
            "research/064.md",
            "research/protocols/064.md",
            "research/review-061/reader.py",
            "research/review-061/roadmap.md",
            "tests/test_pairboost.py",
            "tests/test_pair_replay.py",
            "src/boostpaths/pair_kernel.py",
            "src/boostpaths/pairboost.py",
            "src/boostpaths/autopair.py",
            "src/boostpaths/prefixpair.py",
            "tests/test_autopair.py",
            "tests/test_prefixpair.py",
            "results/063/manifest.json",
            "research/pair063/study063.py",
            "research/pair063/theory.md",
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
    """Reconstruct every one-second main comparison without pandas or SciPy."""
    collected = []
    for group in (
        "cpu",
        "external",
        "prefix",
        "further",
        "third",
        "precision1",
        "precision2",
    ):
        target = "AutoPair" if group in ("cpu", "external") else "PrefixPair"
        raw = {}
        with gzip.open(
            HERE / (group + "_curve.csv.gz"), "rt", encoding="utf-8"
        ) as file:
            for r in csv.DictReader(file):
                if int(r["fit_ns"]) > 1_000_000_000:
                    continue
                key = (r["panel"], r["task"], r["model"])
                by_repeat = raw.setdefault(key, {})
                j = int(r["B"]), int(r["repeat"])
                step = int(r["step"])
                assert step == by_repeat.get(j, (-1,))[0] + 1
                by_repeat[j] = step, float(r["loss"])
        expected = {(b, i) for i in range(6) for b in (64, 128)}
        assert all(set(obs) == expected for obs in raw.values())
        scores = {
            k: statistics.mean(loss for _, loss in v.values()) for k, v in raw.items()
        }
        with (HERE / (group + "_effects.csv")).open(encoding="utf-8") as file:
            rows = [
                r
                for r in csv.DictReader(file)
                if r["metric"] == "loss"
                and r["B"] == "0"
                and r["scope"] == "normal"
                and r["rule"] == "cpu1000"
            ]
        assert len(rows) == 4 * len({k[0] for k in scores})
        for row in rows:
            panel, other = row["panel"], row["other"]
            tasks = [task for p, task, m in scores if p == panel and m == target]
            a = [scores[panel, t, target] for t in tasks]
            b = [scores[panel, t, other] for t in tasks]
            diff = [x - y for x, y in zip(a, b)]
            assert len(diff) == int(row["n"])
            for name, vec in (
                ("estimate", diff),
                ("target_mean", a),
                ("other_mean", b),
            ):
                assert abs(statistics.mean(vec) - float(row[name])) < 1e-12
            assert sum(x < -1e-12 for x in diff) == int(row["wins"])
            assert sum(x > 0.01 for x in diff) == int(row["bad"])
            collected.append({"series": group, "target": target, **row})
    assert sum(r["primary"] == "True" for r in collected) == 6
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=collected[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(collected)
    return buffer.getvalue()


def main(build):
    effects = primary()
    manifest = {
        "study": "064",
        "base": "062eb8c9df727ad5f7f4643dbc7d24247ebd6deb",
        "scope": "Two sequential studies, nested training sizes, six splits per task, old and new panels reported separately.",
        "target": "Log Loss against Gate, GateFull and two CatBoost procedures per stage under a common one-second CPU training budget.",
        "plan": "research/protocols/064.md",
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
        raise ValueError(f"064 manifest mismatch: {changed}")
    if dest.read_text(encoding="utf-8") != effects:
        raise ValueError("Primary contrasts differ")
    print("064 verified", len(manifest["files"]), "files, one-second comparisons")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    main(parser.parse_args().build)
