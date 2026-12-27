"""Build or verify the 061 release index offline with the Python standard library."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "results/061"


def digest(path):
    data = path.read_bytes()
    if path.suffix != ".png":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def sources():
    files = {f for f in HERE.iterdir() if f.is_file() and f.suffix in
             {".md", ".py", ".png", ".txt", ".json", ".csv"}}
    for path in ("research/061.md", "research/protocols/061.md",
                 "tests/test_maxbias.py", "tests/test_maxbias_oracle.py",
                 "src/boostpaths/holdout_data.py", "src/boostpaths/random_sources.py",
                 "research/strong/fresh_data.py", "src/boostpaths/penalty_engines.py",
                 "experiments/054.json", "env/regularization/pyproject.toml"):
        files.add(ROOT / path)
    for name in ("new", "development", "competitors", "pfn"):
        metadata = json.loads((HERE / (name + "_inputs.json")).read_text(encoding="utf-8"))
        for key, expected in metadata["sha256_lf"].items():
            path = (HERE if name == "pfn" else ROOT) / key
            if digest(path) != expected:
                raise ValueError(f"Frozen input changed: {path}")
            files.add(path)
    return dict(sorted((f.relative_to(ROOT).as_posix(), digest(f)) for f in files))


def extract():
    with (HERE / "effects.csv").open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = [r for r in reader if r["metric"] == "loss" and r["subset"] == "all"]
    primary = [(r["panel"], r["B"], r["n"], r["term"]) for r in rows if r["primary"] == "True"]
    if sorted(primary) != [("new", "128", "12", "Max-CatCV"), ("new", "128", "12", "Max-FB")]:
        raise ValueError("Unexpected primary comparisons")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=reader.fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def main(build):
    effects = extract()
    spec = dict(release="v0.42.0", study="061",
                scope="12 additional UCI tasks and 42 separate development tasks.",
                protocol="f5963bb645d4238a96c609aa1c60f3df52a30830",
                implementation="dc0378802ba2ba96e6cd270e6bb0b39e4930a5d8",
                source="research/maxbias/effects.csv", measure="loss", column="delta",
                selection="subset=all, metric=loss. For primary=True use low975 and high975.",
                hashing="SHA-256 of PNG bytes or text after CRLF to LF conversion",
                inputs=sources(), files={"effects.csv": hashlib.sha256(effects.encode()).hexdigest()})
    dest = OUT / "effects.csv"
    manifest = OUT / "manifest.json"
    if build:
        OUT.mkdir(exist_ok=True, parents=True)
        dest.write_text(effects, encoding="utf-8", newline="\n")
        manifest.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8", newline="\n")
    if json.loads(manifest.read_text(encoding="utf-8")) != spec:
        raise ValueError("Manifest mismatch")
    if dest.read_text(encoding="utf-8") != effects:
        raise ValueError("Release table differs from the full analysis")
    print("Verified", len(spec["inputs"]), "inputs and", len(effects.splitlines()) - 1, "contrasts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="replace local release index")
    main(parser.parse_args().build)
