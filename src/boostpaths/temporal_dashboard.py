"""Offline calendar explorer. Includes only aggregates from the 041 release."""
import argparse
import csv
import json
from pathlib import Path


def compact(folder):
    keep = {
        "windows": ("source window horizon method train validation test holdout "
                    "train_auc validation_auc test_auc holdout_auc "
                    "train_gini validation_gini test_gini holdout_gini "
                    "train_brier validation_brier test_brier holdout_brier "
                    "train_calibration validation_calibration test_calibration holdout_calibration "
                    "train_slope validation_slope test_slope holdout_slope "
                    "spread absolute C A").split(),
        "drift": "source window period begin end n events sub_n sub_events psi_mean ks_mean".split(),
        "monthly": "source window method period month rate loss auc gini brier calibration slope".split(),
    }
    out = {}
    for stem, fields in keep.items():
        with (folder/(stem+".csv")).open(encoding="utf-8",newline="") as stream:
            out[stem] = [[(r[f] if f in ("source","period","method","horizon") else
                           None if r[f] == "" else round(float(r[f]),10)) for f in fields]
                         for r in csv.DictReader(stream)]
        out[stem+"_keys"] = fields
    if tuple(len(out[k]) for k in keep) != (352,80,1620):
        raise ValueError("Unexpected number of study aggregates")
    return out


def render(folder):
    payload = json.dumps(compact(folder), separators=(",",":"), allow_nan=False)
    template = Path("templates/temporal.html").read_text(encoding="utf-8")
    if template.count("__REPORT__") != 1 or "<" in payload:
        raise ValueError("Invalid report template or data")
    return template.replace("__REPORT__",payload).encode("utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=Path("results/041"))
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    file = args.out/"credit.html"
    raw = render(args.out)
    if args.check:
        if raw != file.read_bytes():
            raise ValueError("Report differs")
    else:
        file.write_bytes(raw)
