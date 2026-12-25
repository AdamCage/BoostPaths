"""056. Verify all saved histories, decision tables and auxiliary simulations."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from . import risk_analysis, risk_run, rare_risk

EXTRA = (
    "src/boostpaths/risk_analysis.py",
    "src/boostpaths/risk_verify.py",
    "src/boostpaths/multiplicity.py",
    "src/boostpaths/rare_risk.py",
    "research/figure_056.py",
    "research/replay_056.py",
)
OUTPUT = (
    "histories.jsonl.gz",
    "run.json",
    "means.csv",
    "overall.csv",
    "gate.csv",
    "pairs.csv",
    "interaction.csv",
    "drift.csv",
    "warnings.json",
    "comparison.png",
    "multiplicity_states.csv.gz",
    "multiplicity_summary.csv",
    "rare_runs.csv.gz",
    "rare_means.csv",
    "rare_pairs.csv",
)


def verify(out, seal=False):
    data = dict(
        stage=56,
        inputs={name: risk_run.digest(name) for name in (*risk_run.INPUTS, *EXTRA)},
        artifacts={name: risk_run.sha256((out / name).read_bytes()).hexdigest() for name in OUTPUT},
    )
    path = out / "manifest.json"
    if not seal and json.loads(path.read_bytes()) != data:
        raise ValueError("Manifest mismatch")
    risk_analysis.execute("verify", out)
    rare_risk.verify(out)
    subprocess.run(
        [sys.executable, "-m", "boostpaths.multiplicity", "verify", "--out", str(out)], check=True
    )
    if seal:
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("056 verified", len(data["inputs"]), "inputs", len(OUTPUT), "artifacts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/056"))
    parser.add_argument("--seal", action="store_true")
    args = parser.parse_args()
    verify(args.out, args.seal)
