"""Build the stand-alone Russian report from the catalogue and explicitly released score ledgers.

No globbing of result directories. Without --include the only evidence read is historical.
No local input arrays, row-level predictions, training models or external requests.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from graphlib import TopologicalSorter
import json
import math
from pathlib import Path
import re

from .inventory import BASE, HERE, IDS, OUT
from .registry import read_csv

# A verified subclass/import is stronger evidence than sharing an idea.
CODE = {
    "061/060": "maxbias.py:12",
    "127/115": "adaptive_split.py:13",
    "128/117": "adaptive_paths.py:109",
    "181/177": "mixed_subtree.py:34",
    "198/193": "aligned_routes.py:63",
    "211/198": "scale_paths/ensemble.py:78",
    "238/237": "refit_paths/model.py:116",
    "262/261": "weave_paths/model.py:106",
    "265/261": "profile_paths/model.py:14",
}
# Specific lines showing reversals, or the choice of a new primary control.
CONFLICT = {"048":3, "107":5, "158":5, "169":5, "178":5, "218":10,
            "227":5, "244":5, "247":5, "249":15, "263":50}
DOCS = ("AUDIT LINEAGE LOST SHORTLIST PROTOCOL BENCHMARK ABLATIONS DECISIONS MODEL_CARD "
        "REPRODUCE EXECUTIVE_SUMMARY TRAJECTORY FACTORIAL INTERACTIONS TREE_CONTROLS "
        "TRAJECTORY_MECHANISM INTERACTIONS_MECHANISM LEAVES FIELD_REFIT FIELD_REFIT_MECHANISM "
        "COHORT_CONTROLS CATBOOST_GUARD MAXBIAS_CONTROL CONTROL_RESULTS COMPATIBILITY EXTERNAL "
        "resources API CLAIMS CONFIRM reviews/challenge reviews/statistics reviews/external reviews/effects reviews/sensitivity").split()
ARCHIVE = ("studies methods variants mechanisms evidence sources lineage longlist numbers pointers "
           "second_pass").split()
REQUIRED = "folds tasks families ranking pairs slices coverage".split()
EXTRA = "frontier contrasts effects growth ba_sensitivity node_audit geometry controls identity matching".split()
TEXT = set(("mode method task family slice status reference candidate worst worst_task worst_family "
            "best_family contrast subset panel").split()) - {"worst"}


def _history(folder):
    cards = [json.loads(s) for s in (folder/"studies.jsonl").read_bytes().splitlines()]
    if [c["id"] for c in cards] != IDS or any(c["origin"] != "historical" or c["snapshot"] != BASE
                                               for c in cards):
        raise ValueError("Missing or unexpected historical records")
    edges = Counter((c["id"], p, t, c["evidence_id"], c["refs"][0])
                    for c in cards for t, p in c["links"])
    check = Counter((r["study"], r["parent"], r["relation"], r["evidence_id"], r["reference"])
                    for r in read_csv(folder/"lineage.csv"))
    if check != edges or not all(p in IDS and i != p for i, p, *_ in edges):
        raise ValueError("Genealogy and evidence mismatch")
    graph = TopologicalSorter()
    for i, p, kind, *_ in edges:
        if kind == "inherits":
            graph.add(i, p)
        if kind in ("contradicts", "replaces"):
            proof = f"research/{i}.md:{CONFLICT[i]}"
            if proof not in cards[int(i)-1]["refs"]:
                raise ValueError(f"Missing evidence for {i} and {p}")
    tuple(graph.static_order())
    return cards


def _scalar(field, value):
    if field in TEXT or field.endswith("_omit"):
        return value
    if value == "":
        return None
    if value in ("True", "False"):
        return value == "True"
    try:
        n = float(value)
    except ValueError:
        return value
    if not math.isfinite(n):
        raise ValueError("Nonfinite report entry")
    return n if not n.is_integer() else int(n)


def _pack(rows, fields=None):
    if not rows:
        return []
    fields = fields or list(rows[0])
    return [fields] + [[_scalar(k, r[k]) for k in fields] for r in rows]


def _check(tables, panel):
    """Independently check the loss denominators against the released fold ledger."""
    rows = tables["folds"]
    if not rows or any(r["origin"] != "new" or r["panel"] != panel for r in rows):
        raise ValueError("Unexpected panel or origin")
    units = defaultdict(dict)
    group = {}
    failures = Counter()
    jobs = defaultdict(set)
    for r in rows:
        key = (r["mode"], r["method"], r["task"])
        fold = int(r["fold"])
        if fold in units[key] or group.setdefault(r["task"], r["family"]) != r["family"]:
            raise ValueError("Duplicate score or changed family")
        units[key][fold] = float(r["loss"])
        jobs[r["mode"]].add((r["task"], fold))
        failures[key[:2]] += r["status"] != "ok"

    def indexed(name, cols):
        records = tables[name]
        lookup = {tuple(r[k] for k in cols.split()): r for r in records}
        if len(lookup) != len(records) or any(r["panel"] != panel for r in records):
            raise ValueError("Duplicate or mixed panel in "+name)
        return lookup

    def mean(seq):
        return math.fsum(seq)/len(seq)

    def verify(expected, table, column="loss"):
        if expected.keys() != table.keys() or any(
                not math.isclose(mean(v), float(table[k][column]), abs_tol=1e-12, rel_tol=0.)
                for k, v in expected.items()):
            raise ValueError("Inconsistent report aggregate")

    verify({k: list(f.values()) for k, f in units.items()}, indexed("tasks", "mode method task"))
    families = defaultdict(list)
    for (mode, method, task), folds in units.items():
        families[mode, method, group[task]].append(mean(folds.values()))
    verify(families, indexed("families", "mode method family"))
    methods = defaultdict(list)
    for (mode, method, _), vals in families.items():
        methods[mode, method].append(mean(vals))
    ranking = indexed("ranking", "mode method")
    verify(methods, ranking)
    for k, r in ranking.items():
        if (len(jobs[k[0]]) != int(r["folds"]) or failures[k] != int(r["failures"]) or
                sum(len(units[m, a, t]) for m, a, t in units if (m, a) == k) != len(jobs[k[0]])):
            raise ValueError("Inconsistent coverage")
    expected = {(m, a, b): [mean(values)-mean(control)] for (m, a), values in methods.items()
                for (n, b), control in methods.items() if m == n and a != b}
    verify(expected, indexed("pairs", "mode candidate reference"), "mean")


def _read_set(root, name):
    if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]*", name) or name == "smoke":
        raise ValueError(f"Unknown result set {name}")
    directory = root/name
    if directory.resolve().parent != root.resolve():
        raise ValueError("Result set outside the published directory")
    panel = name if name in ("D", "S", "H") else "D"
    tables = {k: read_csv(directory/f"{k}.csv") for k in REQUIRED+EXTRA
              if k in REQUIRED or (directory/f"{k}.csv").is_file()}
    _check(tables, panel)
    # Keep only report fields. The complete files remain linked for independent checks.
    fields = {"folds":"mode method task fold status loss cpu wall p95".split()}
    packed = {k: _pack(rows, fields.get(k)) for k, rows in tables.items()}
    return dict(panel=panel, tables=packed)


def payload(include=(), folder=OUT):
    if len(set(include)) != len(include):
        raise ValueError("Duplicate result set")
    cards = _history(folder)
    rule = json.loads((HERE/"decision_rule.yaml").read_bytes())
    sets = {name: _read_set(folder, name) for name in include}
    selected, decisions = {}, {}
    if "D" in sets:
        choice = json.loads((folder/"D/C.json").read_bytes())
        selected = {k: choice[k] for k in ("short", "budget", "long", "fixed")}
    for panel in ("D","S","H"):
        if panel in sets:
            path = folder/panel/("U.json" if panel=="D" else "decision.json")
            if path.exists():
                decision = json.loads(path.read_bytes())
                keys = "c u winner required descriptive_only passed superiority comparisons".split()
                decisions[panel] = {k:decision[k] for k in keys if k in decision}
    return dict(cards=cards, sets=sets, rule=rule, selected=selected, code=CODE, snapshot=BASE,
                decisions=decisions, conflict=CONFLICT,
                candidates=json.loads((HERE/"candidates.json").read_bytes())["candidates"],
                docs=[k for k in DOCS if (HERE/(k+".md")).is_file()],
                archive=[k for k in ARCHIVE if (folder/(k+".csv")).is_file()],
                historical=read_csv(HERE/"reviews/challenge.csv"))


def render(data):
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    template = (HERE/"report.html").read_text(encoding="utf-8")
    script = (HERE/"report.js").read_text(encoding="utf-8")
    return template.replace("/* SCRIPT */", script).replace("/* DATA */", raw.replace("<", r"\u003c"))


def build(include=(), folder=OUT):
    result = render(payload(include, folder))
    target = folder/"REPORT.html"
    target.write_text(result, encoding="utf-8", newline="\n")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include", nargs="+", default=[], metavar="RELEASED_SET")
    print(build(parser.parse_args().include))
