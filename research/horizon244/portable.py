"""SGEMM portable model for the first validation selection of AdaptiveCanopyBoost."""
import argparse
from gzip import decompress
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.canopy243 import export

OUT = ROOT / "results/244"
MODEL = OUT/"select.json.gz"


def winner():
    items = [json.loads(row) for row in (OUT/"runs.jsonl").read_bytes().splitlines()]
    contenders = [r for mode in ("canopy","free") for r in items
                  if (r["task"],r["seed"],r["model"])==("sgemm",export.SEED,mode)]
    if len(contenders)!=2:
        raise ValueError("Missing validation contenders")
    best = min(contenders,key=lambda r:r["details"]["path_losses"][0])
    if (best["model"],best["details"]["rounds"])!=("free",[601]):
        raise ValueError("Changed validation selection")
    return best


def verify():
    doc = json.loads(decompress(MODEL.read_bytes()))
    if ([e["x"] for e in doc["examples"]]!=export.PROBES or
            len(doc["trees"])!=winner()["details"]["rounds"][0]):
        raise ValueError("Changed export")
    base = doc["examples"][0]["raw"]
    for row in doc["examples"]:
        if (row["raw"]!=export.portable(doc,row["x"]) or
                abs(row["raw"]-sum(row["phi"])-base)>1.e-12):
            raise ValueError("Inconsistent example")
    return len(doc["trees"])


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--build",action="store_true")
    mode.add_argument("--refit",action="store_true")
    args = cli.parse_args()
    if args.build or args.refit:
        blob = export.refit(winner())
        if args.build:
            with MODEL.open("xb") as f:
                f.write(blob)
        elif decompress(blob)!=decompress(MODEL.read_bytes()):
            raise ValueError("Different ensemble")
    print("Selected trees",verify())
