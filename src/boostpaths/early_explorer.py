"""Build the 045 offline scenario explorer from published aggregate data."""
from pathlib import Path
import argparse
import csv
import json

ROOT = Path("results/045")
NAMES = ["order","base","plugin","weighted","zero"]


def read(stem):
    with (ROOT/(stem+".csv")).open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def render():
    data = {}
    forecasts, targets = read("forecasts"), read("targets")
    if len(forecasts)!=672:
        raise ValueError("Incomplete panel")
    for f,t in zip(forecasts, targets, strict=True):
        if any(f[k]!=t[k] for k in ("world","rep","horizon","test_x","target_x","free","conservative")):
            raise ValueError("Mismatched prediction")
        # No model files or client-level scores.
        row = dict(world=f["world"],rep=int(f["rep"]))
        row.update({name:float(f[name]) for name in NAMES})
        row["shuffle"] = [float(f["shuffle"+str(j)]) for j in range(8)]
        row.update({k:float(t[k]) for k in ("expected","observed","expected_test",
                                           "expected_holdout","observed_test","observed_holdout")})
        data.setdefault(f["horizon"],[]).append(row)
    if len(data)!=7 or any(len(group)!=96 for group in data.values()):
        raise ValueError("Invalid history counts")
    payload = json.dumps(data,allow_nan=False,separators=(",",":"))
    html = Path("templates/early.html").read_text(encoding="utf-8")
    if "<" in payload or html.count("__PANEL__")!=1:
        raise ValueError("Invalid template")
    return html.replace("__PANEL__",payload).encode("utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    file = ROOT/"monitor.html"
    raw = render()
    if args.check:
        if raw!=file.read_bytes():
            raise ValueError("Explorer differs")
    else:
        file.write_bytes(raw)
