"""Stand-alone integrity and paired comparison checks. Run from the repo root."""

import argparse
import csv
from collections import defaultdict
import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import fmean, median

if __package__:
    from . import audit
else:
    import audit

OUT = Path("results/254")
MANIFEST = OUT / "manifest.json"


def digest(path):
    if path.suffix in (".py", ".md", ".html"):
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def manifest():
    files = [Path("research/254.md"), Path("output/pdf/ExpressionBoost.pdf")]
    files.extend(
        f
        for f in Path("research/expression254").iterdir()
        if f.suffix in (".md", ".py")
    )
    files.extend(Path("src/boostpaths/expression_paths").glob("*.py"))
    files.extend(Path("tests").glob("test_expression254*.py"))
    files.extend(f for f in OUT.rglob("*") if f.is_file() and f != MANIFEST)
    return {f.as_posix(): digest(f) for f in sorted(files)}


def rows(table):
    with (OUT / (table + ".csv")).open(encoding="utf-8", newline="") as src:
        yield from csv.DictReader(src)


def require(ok, label):
    if not ok:
        raise ValueError(label)


def near(a, b):
    require(isclose(float(a), float(b), rel_tol=1.0e-12, abs_tol=1.0e-13), (a, b))


def paired():
    samples = defaultdict(dict)
    for r in rows("metrics"):
        key = r["panel"], r["regime"], r["source"], r["method"]
        require(r["seed"] not in samples[key], "Duplicated split")
        samples[key][r["seed"]] = float(r["loss"])
    sources = defaultdict(dict)
    expected = 0
    for r in rows("summary"):
        panel, regime, source, m = r["panel"], r["regime"], r["source"], r["method"]
        if source != "all":
            vals = samples[panel, regime, source, m]
            near(r["n"], len(vals))
            near(r["loss"], fmean(vals.values()))
            if panel == "real":
                sources[regime, m][source] = fmean(vals.values())
        elif panel == "real":
            near(r["n"], 6)
            near(r["loss"], fmean(sources[regime, m].values()))
        expected += 1
    count, passed = 0, 0
    for r in rows("contrasts"):
        panel, regime, source = r["panel"], r["regime"], r["source"]

        def get(method):
            if panel == "real":
                return sources[regime, method]
            return samples[panel, regime, source, method]

        left, right = get(r["candidate"]), get(r["control"])
        require(left.keys() == right.keys(), "Unpaired units")
        delta = [v - right[k] for k, v in left.items()]
        loo = [fmean(delta[:i] + delta[i + 1 :]) for i in range(len(delta))]
        for key, val in (
            ("mean", fmean(delta)),
            ("median", median(delta)),
            ("worst", max(delta)),
            ("n", len(delta)),
            ("loo_min", min(loo)),
            ("loo_max", max(loo)),
            ("wins", sum(d < -1e-12 for d in delta)),
            ("losses", sum(d > 1e-12 for d in delta)),
            ("ties", sum(abs(d) <= 1e-12 for d in delta)),
        ):
            near(r[key], val)
        if r["gate"]:
            gate = (
                fmean(delta) <= -0.002
                and max(loo) < 0
                and sum(d < -1.0e-12 for d in delta) > len(delta) / 2
                and float(r["cpu_ratio"]) <= 1.5
            )
            require(int(r["gate"]) == int(gate), "Primary decision")
            count += 1
            passed += int(gate)
    require(count == 2, "Primary contrast count")
    print(f"254: {expected} means, {count} primary contrasts, {passed} gates passed.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--deep", action="store_true")
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    for path, expected in json.loads((OUT / "history.json").read_bytes())[
        "code"
    ].items():
        require(digest(Path(path)) == expected, path)
    print(audit.run(OUT, deep=args.deep))
    paired()
    hashes = manifest()
    if args.build:
        MANIFEST.write_bytes(
            (json.dumps(hashes, indent=2, sort_keys=True) + "\n").encode()
        )
    require(json.loads(MANIFEST.read_bytes()) == hashes, "Manifest mismatch")
    print(f"254 verified {len(hashes)} file hashes.")


if __name__ == "__main__":
    main()
