"""Reproduce the published decisions or start fresh clocks in a separate workspace."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path.cwd()
OUT = ROOT / "results/254"


def compare(work):
    """Compare every prediction and structural field, inventory resource differences."""

    def load(path):
        with gzip.open(path / "external.jsonl.gz") as stream:
            for line in stream:
                yield json.loads(line)

    changes = []
    timings = {"one_ns": 0, "batch_ns": 0}
    cases = records = 0
    for a, b in zip(load(OUT), load(work), strict=True):
        cases += 1
        path = work / "nodes" / (a["key"] + ".csv.gz")
        if hashlib.sha256(path.read_bytes()).hexdigest() != a["nodes"]:
            raise ArithmeticError(f"Different nodes for {a['key']}")
        for x, y in zip(a["records"], b["records"], strict=True):
            records += 1
            u, v = x["row"], y["row"]
            for key in timings:
                timings[key] += int(u.pop(key) != v.pop(key))
            if u["method"].startswith("catboost") and u["bytes"] != v["bytes"]:
                changes.append(
                    dict(
                        key=a["key"],
                        method=u["method"],
                        regime=u["regime"],
                        original=u.pop("bytes"),
                        repeat=v.pop("bytes"),
                    )
                )
        if a != b:
            raise ArithmeticError(f"Different external replay for {a['key']}")
    result = dict(
        cases=cases,
        records=records,
        changed_timings=timings,
        catboost_size_differences=changes,
        other_differences=0,
    )
    print(result)
    (work / "replay.json").write_bytes((json.dumps(result, indent=2) + "\n").encode())
    return result


def replicate(mode, workers):
    target = ROOT / "outputs/expression254" / mode
    work = target / "results/254"
    work.mkdir(parents=True, exist_ok=True)
    protocol = (OUT / "protocol.json").read_bytes()
    marker = target / "run.sha256"
    files = ["protocol.json", "pilot.json", "history.json"]
    if mode == "replay":
        files += ["decisions.jsonl.gz", "decisions.sha256"]
    signature = hashlib.sha256(
        protocol + mode.encode() + b"".join((OUT / f).read_bytes() for f in files)
    ).hexdigest()
    if marker.exists():
        if marker.read_text() != signature:
            raise ValueError("This checkpoint belongs to a different study")
    elif list(work.iterdir()):
        raise FileExistsError("Use a fresh checkout")
    else:
        marker.write_text(signature)
    for f in files:
        dest = work / f
        if not dest.exists():
            shutil.copyfile(OUT / f, dest)
        if dest.read_bytes() != (OUT / f).read_bytes():
            raise ValueError(f"{dest} differs")
    inherited = json.loads((OUT / "history.json").read_bytes())["code"]
    for filename, digest in (inherited | json.loads(protocol)["code"]).items():
        if filename.startswith("results/"):
            continue
        dest = target / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copyfile(filename, dest)
        if (
            hashlib.sha256(dest.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            != digest
        ):
            raise ValueError(f"{filename} differs")
    for f in (ROOT / "research/expression254").glob("*.py"):
        if not (target / f.relative_to(ROOT)).exists():
            shutil.copyfile(f, target / f.relative_to(ROOT))
    # Only use the two public inputs from the checked-out repository and the
    # four public files of this panel. All copies stay in the ignored workspace.
    for f in ("data_banknote_authentication.txt", "winequality-red.csv"):
        src = Path("data/public/transfer") / f
        (target / src).parent.mkdir(parents=True, exist_ok=True)
        if not (target / src).exists():
            shutil.copyfile(src, target / src)
    for i in (17, 52, 176, 350):
        src = Path(f"outputs/holdout-data/{i}.csv")
        if src.exists() and not (target / src).exists():
            (target / src).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, target / src)
    env = dict(os.environ, PYTHONPATH=str(target / "src"), PYTHONUTF8="1")
    for k in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        env[k] = "1"

    def run(module, *options):
        subprocess.run(
            [sys.executable, "-m", "research.expression254." + module, *options],
            env=env,
            cwd=target,
            check=True,
        )

    run("data")
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from research.expression254.experiment import warm; warm()",
        ],
        env=env,
        cwd=target,
        check=True,
    )
    run("run", "all", "--workers", str(workers))
    run("tables", "--build")
    if mode == "replay":
        compare(work)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("replay", "clocks"))
    p.add_argument("--workers", type=int, default=14)
    args = p.parse_args()
    replicate(args.mode, args.workers)
