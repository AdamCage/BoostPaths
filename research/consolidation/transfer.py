"""Reuse complete frozen jobs, with no free search. See COMPATIBILITY.md."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np

from . import statistics as stats
from .engine import OUT, HERE, read_json, save, atomic, sha, fingerprint
from .score import csv_blob, read_csv, read_lines

BLOCKS = [
    ["adaptive131", "axis131"],
    ["aligned198", "off198"],
    ["axis237", "refit238"],
    ["axis252", "common252", "cycle252", "clip252"],
    ["strand261", "tree261"],
    ["weave262", "bare262"],
]


def registration(freeze=False):
    f = OUT / "transfer_plan.json"
    d = dict(code=sha(Path(__file__)), rules=sha(HERE/"decision_rule.yaml"),
             reasoning=sha(HERE/"COMPATIBILITY.md"), blocks=BLOCKS, jobs=sha(OUT/"D.freeze.json"))
    if freeze:
        save(f,d)
    if read_json(f) != d:
        raise ValueError("Changed transfer registration")
    return sha(f)


def key(m, mode):
    return m if mode == "budget" else m+"-fixed"


def candidates(rows, locks, c):
    switches = next((b for b in BLOCKS if c in b), [c])
    by_key = {l["job"]["key"]:l for l in locks}
    eligible = {l["job"]["method"] for l in locks if len(l["attempts"]) > 1}
    output, outside = [], set()
    for r in rows:
        mode, m = r["mode"], r["method"]
        if m not in switches or mode not in ("budget", "fixed") or mode == "fixed" and m not in eligible:
            continue
        a = key(m, mode)
        if mode == "fixed" and float(r["cpu"]) > by_key[r["key"]]["job"]["B"]:
            outside.add(a)
        output.append(dict(r, method=a, mode="budget", source_mode=mode, source_method=m))
    return output, outside


def pick(pairs, c, outside):
    rule = stats.RULES["D"]
    out = []
    for r in pairs:
        if r["reference"] != c:
            continue
        m = r["candidate"]
        delta, ratio = float(r["mean"]), float(r["p95_ratio"])
        reason = ("failed" if int(r["failures"]) else "outside_B" if m in outside else
                  "quality" if delta <= stats.RULES["S"]["loss_max"] else
                  "efficiency" if delta <= rule["within"] and ratio <= stats.RULES["S"]["p95_ratio_upper"] else "insufficient")
        out.append(dict(method=m, reason=reason, delta=delta, p95_ratio=ratio))
    accepted = [r for r in out if r["reason"] in ("quality","efficiency")]
    return (min(accepted, key=lambda x:(x["delta"], x["p95_ratio"], x["method"]))["method"]
            if accepted else c), out


def run():
    reg = registration()
    base = OUT/"D"
    c = read_json(base/"C.json")["budget"]
    raw = read_csv(base/"folds.csv")
    locks = read_lines(OUT/"D.locks.jsonl")
    rows, outside = candidates(raw, locks, c)
    if not rows or len(set(r["task"] for r in rows)) != len(set(r["task"] for r in raw)):
        raise ValueError("Transfer coverage")
    out = OUT/"transfer"
    atomic(out/"folds.csv", csv_blob(rows))
    expected = [(r["mode"],r["task"],int(r["fold"]),r["method"]) for r in rows]
    pairs = stats.summarize(rows,"D",out,expected=expected) if len({r["method"] for r in rows}) > 1 else []
    u, attempts = pick(pairs, c, outside)
    selected = [r for r in rows if r["method"] == u]
    # Store every family-level difference of differences.
    interactions = []
    if pairs:
        by_family = defaultdict(dict)
        for r in read_csv(out/"families.csv"):
            by_family[r["family"]][r["method"]] = float(r["loss"])
        for f, loss in by_family.items():
            for method in sorted(loss):
                if method == c or method.endswith("-fixed") or method+"-fixed" not in loss:
                    continue
                interactions.append(dict(family=f, c=c, switch=method, base=loss[c],
                    first_only=loss[c+"-fixed"], switched=loss[method], both=loss[method+"-fixed"],
                    interaction=loss[method+"-fixed"]-loss[method]-loss[c+"-fixed"]+loss[c]))
        if interactions:
            atomic(out/"interactions.csv",csv_blob(interactions))
    result=dict(c=c, u=u, registered=reg, attempts=attempts, folds=sha(out/"folds.csv"),
                selected=selected[0]["source_method"], mode=selected[0]["source_mode"],
                n_folds=len(selected), basis=sha(base/"C.json"))
    save(base/"U.json",result)
    print(result)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("step", choices=("freeze","run"))
    if p.parse_args().step == "freeze":
        print(registration(True))
    else:
        run()
