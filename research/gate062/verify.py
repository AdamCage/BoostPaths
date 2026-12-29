"""Verify the frozen 062 files and the two primary contrasts, offline with stdlib."""

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "results" / "062"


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
            "research/062.md",
            "research/protocols/062.md",
            "research/review-061/reader.py",
            "research/review-061/roadmap.md",
            "tests/test_gate062.py",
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
    assert len(rows) == 2 and {r["shape"] for r in rows} == {"linear", "sign"}
    for r in rows:
        assert (r["term"], r["norm"], r["rival"], r["metric"], int(r["n"])) == (
            "difference",
            "natural",
            "early",
            "cal",
            128,
        )
        assert abs(float(r["level"]) - 0.975) < 1.0e-12
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=reader.fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def main(build):
    effects = primary()
    manifest = {
        "study": "062",
        "base": "062eb8c9df727ad5f7f4643dbc7d24247ebd6deb",
        "scope": "Synthetic mechanism, 128 paired histories per condition. Separate exploration on 42 known development tasks.",
        "target": "Calibrated Gate minus Early at theta=0.5 minus the same at theta=0, 97.5% paired t intervals.",
        "plan": "research/protocols/062.md",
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
        raise ValueError(f"062 manifest mismatch: {changed}")
    if dest.read_text(encoding="utf-8") != effects:
        raise ValueError("Primary contrasts differ")
    print("062 verified", len(manifest["files"]), "files, two primary contrasts")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    main(parser.parse_args().build)
