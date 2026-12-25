"""Build the offline first-nine review exercise from the frozen experiment 020."""
import argparse
import csv
from itertools import product
import json
from math import isclose, isfinite
from pathlib import Path

from .cli import sha


ROOT = Path("results/020")
TEMPLATE = Path("templates/review_nine.html")
ALGORITHMS = ("catboost", "xgboost", "lightgbm")
LAWS = ("credit", "threshold")
METHODS = ("challenger", "ordered", "ratio", "context", "permuted", "forest", "score", "step", "amount")
FIELDS = ("revenue", "q", "logistic", "trees", "p_repeat", "p_fade", *METHODS)
KEY = ("algorithm", "replicate", "law")
HISTORIES = 96
N = 9


def read(path, schema):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if sorted(reader.fieldnames or []) != sorted(schema):
            raise ValueError(f"Unexpected columns in {path.name}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Incomplete or extra fields in {path.name}")
            yield row


def numbers(row):
    x = {name: float(row[name]) for name in FIELDS}
    if not all(isfinite(v) and v >= 0 for v in x.values()):
        raise ValueError("Invalid score")
    if (not 25 < x["amount"] <= 50 or x["revenue"] <= 0
            or max(x[k] for k in ("q", "logistic", "trees", "p_repeat", "p_fade")) > 1
            or x["p_fade"] > x["p_repeat"]):
        raise ValueError("Out-of-range input or probability")
    derived = dict(ratio=x["amount"]/x["revenue"], step=(x["amount"]-25)/x["revenue"],
                   score=x["q"], challenger=abs(x["logistic"]-x["q"]),
                   forest=abs(x["trees"]-x["q"]))
    if not all(isclose(v, x[k], rel_tol=0, abs_tol=1e-14) for k, v in derived.items()):
        raise ValueError("Diagnostic score does not match model inputs")
    return x


def prepare(root=ROOT):
    """Keep original precision for ranking. Store the oracle separately from visible features."""
    manifest = json.loads((root / "manifest.json").read_bytes())
    if manifest["id"] != "020" or any(
        sha(root / name) != manifest["files"][name] for name in ("scores.csv", "choices.csv")
    ):
        raise ValueError("Results differ from the 020 manifest")

    panels = {key: {} for key in product(ALGORITHMS, map(str, range(HISTORIES)), LAWS)}
    for row in read(root / "scores.csv", (*KEY, "row", *FIELDS)):
        key = tuple(row[k] for k in KEY)
        index = int(row["row"])
        if key not in panels or index not in range(N) or index in panels[key]:
            raise ValueError("Duplicate or unknown request")
        panels[key][index] = numbers(row)
    if any(len(group) != N for group in panels.values()):
        raise ValueError("Incomplete panel")

    visible = [k for k in FIELDS if not k.startswith("p_")]
    groups = {}
    for row in read(root / "choices.csv", (*KEY, "switched", *METHODS)):
        key = tuple(row[k] for k in KEY)
        name = "-".join(key)
        if key not in panels or name in groups:
            raise ValueError("Duplicate or unknown choice")
        rows = [panels[key][i] for i in range(N)]
        picks = {m: max(range(N), key=lambda i: rows[i][m]) for m in METHODS}
        if any(picks[m] != int(row[m]) for m in METHODS):
            raise ValueError("Recorded choice differs from maximum score")
        truth = {}
        for law in ("repeat", "fade"):
            p = [r["p_" + law] for r in rows]
            best = max(range(N), key=lambda i: abs(rows[i]["q"]-p[i]))
            truth[law] = {"p": p, "best": best}
        if int(row["switched"]) != int(truth["repeat"]["best"] != truth["fade"]["best"]):
            raise ValueError("Recorded scenario switch differs")
        groups[name] = dict(rows=[[r[k] for k in visible] for r in rows], picks=picks, truth=truth)
    if len(groups) != len(panels):
        raise ValueError("Missing choices")
    return dict(fields=visible, groups=groups, histories=HISTORIES)


def render(root=ROOT, template=TEMPLATE):
    source = template.read_text(encoding="utf-8")
    payload = json.dumps(prepare(root), allow_nan=False, separators=(",", ":"), sort_keys=True)
    if source.count("__NINE_DATA__") != 1 or "<" in payload:
        raise ValueError("Invalid page template or embedded data")
    return source.replace("__NINE_DATA__", payload).encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--verify", action="store_true", help="compare without writing")
    args = parser.parse_args()
    path = args.root / "review.html"
    data = render(args.root)
    if args.verify:
        if path.read_bytes() != data:
            raise ValueError("Review page differs from experiment 020")
    else:
        path.write_bytes(data)
    print("Verified" if args.verify else "Wrote", path, sha(path))


if __name__ == "__main__":
    main()
