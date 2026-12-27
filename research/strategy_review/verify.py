"""Check release 059 inputs, review artefacts, links, paired data and selected summaries."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MANIFEST = HERE / "manifest.json"


def digest(path):
    data = path.read_bytes()
    if path.suffix in {".md", ".py", ".csv", ".json"}:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def check(record=False):
    release = REPO / "results/059"
    meta = json.loads((release/"manifest.json").read_text(encoding="utf-8"))
    for loc, fields in [(REPO, "inputs"), (release, "files")]:
        for name, value in meta[fields].items():
            assert digest(loc/name) == value, name
    original = pd.read_csv(REPO/meta["source"], keep_default_na=False)
    effects = pd.read_csv(release/"effects.csv")
    assert len(effects) == 16
    for name in effects.columns[3:]:
        a, b = name.split("_minus_")
        u = original[(original.measure == "risk") & (original.a == a) & (original.b == b)]
        paired = effects.merge(u, on=["k", "world", "n"], validate="1:1")
        assert len(paired) == 16
        np.testing.assert_allclose(paired[name], paired.delta, atol=1e-11, rtol=0)
    print("Release 059 verified, including 48 differences")
    count = 0
    for file in HERE.glob("*.md"):
        for target in re.findall(r"\]\(([^)]+)\)", file.read_text(encoding="utf-8")):
            if target.startswith(("http:", "https:", "#")):
                continue
            path = file.parent/target.split("#", 1)[0]
            assert path.exists() or (record and path == MANIFEST), (file.name, target)
            count += 1
    print(count, "local links OK")
    for name, n in [("bridge",336), ("mixture",336), ("random",168), ("local",384), ("stress",384)]:
        v = pd.read_csv(HERE/(name+"_runs.csv"), keep_default_na=False)
        key = ["world","r"] if "world" in v.columns else ["task","repeat"]
        assert len(v) == n and not v.duplicated(key).any()
        assert np.isfinite(v.select_dtypes(include="number")).all().all()
    for path in ("bridge", "mixture", "random_split", "local_checks", "local_probe", "stress"):
        result = subprocess.run([sys.executable, "-B", HERE/(path+".py")], cwd=REPO,
                                stdout=subprocess.PIPE, check=True)
        print(path, "OK")
    # Cross-check selected numbers from per-repetition records.
    raw = pd.read_csv(HERE/"mixture_runs.csv")
    s = raw.groupby("task").mean(numeric_only=True)
    np.testing.assert_allclose([s.std_cal.mean(), s.std_cv.mean(), s.std_hard.mean(), s.std_full.mean()],
                               [.356227, .360701, .360753, .364611], atol=5.1e-7, rtol=0)
    series = pd.read_csv(HERE/"stress_runs.csv", keep_default_na=False)
    assert set(series.world) == {"null", "equal", "contrast"}
    eq = series[series.world == "equal"]
    assert abs((eq.group_loss-eq.cv).mean()+.028372) < 5.1e-7
    assert (eq.j_loss == 5).sum() == 90


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="Replace the review checksum manifest after checks")
    args = parser.parse_args()
    check(args.record)
    files = {f.name:digest(f) for f in sorted(HERE.iterdir()) if f.is_file() and f != MANIFEST
             and f.suffix in (".py", ".md", ".csv", ".png")}
    if args.record:
        MANIFEST.write_text(json.dumps(files, indent=2)+"\n", encoding="utf-8", newline="\n")
    else:
        saved = json.loads(MANIFEST.read_text(encoding="utf-8"))
        assert saved == files, [k for k in saved.keys() | files.keys() if files.get(k) != saved.get(k)]
    print(len(files), "files verified")
