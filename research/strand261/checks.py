"""Audit path selection, cross-group roles and the consistency of recorded solutions."""
import json
from math import isclose, isfinite, sqrt

from research.crest260 import checks as baseline, tables as old
from research.strand261 import ledger as l
from research.strand261.ledger import require

PROTOCOL = "e3f99809f254a7ff164dc7e03d53ec4440fe93dd59816b99006682475cd889d0"


def inspect_bank(d, info):
    p, columns, q, b = info["width"], d["columns"], d["norms"], d["rhs"]
    require(len(columns) == len(q) == len(b) and all(0 <= v < float("inf") for v in q)
            and all(isfinite(x) for x in b) and 3 <= d["groups"] <= info["groups"][0]
            and 0 < d["prior"] < 1 and set(d["fits"]) == set(l.METHODS)-{"tree"}, "Training ledger")
    for fields, block, size in columns:
        require(sorted(set(fields)) == fields and 1 <= len(fields) <= 3 and 0 <= fields[0] <= fields[-1] < p
                and block in (2, int(len(fields) > 1)) and size >= 2, "Dictionary key")
    charge = 2.5*sqrt(2.)*d["prior"]*(1.-d["prior"])
    for k, fit in d["fits"].items():
        comp, logit, theta = fit["components"], fit["logistic"], fit["theta"]
        require(len(theta) == len(q) and all(0 <= t < float("inf") for t in theta)
                and comp["charge"] == charge and comp["value"] <= 1.e-8
                and 0 <= comp["gap"] < float("inf") and 0 <= logit["gap"] < float("inf")
                and 0 <= logit["value"] <= logit["start"]+1.e-8
                and 0 <= logit["steps"] <= 500 and isfinite(logit["intercept"]), "Objective")
        active, cells, eligible = 0, 0, 0
        for (fields, block, size), c, r, a in zip(columns, q, b, theta, strict=True):
            use = sqrt(c) > 1.e-3 and (k != "single" or len(fields) == 1)
            eligible += int(use)
            if not use:
                require(a == 0., "Excluded component")
            elif k == "diagonal":
                u = max(0., (r/sqrt(c)-charge)/1.02)
                target = u/sqrt(c) if u >= 1.e-9 else 0.
                require(isclose(a, target, rel_tol=1.e-9, abs_tol=1.e-10), "Diagonal solution")
            if a > 0.:
                active += 1
                cells += size
        require(active == comp["active"] and eligible == comp["eligible"] and logit["cells"] == cells,
                "Fitted table count")


def inspect_fit(fit, info, ancestor):
    inspect_bank(fit["dictionary"], info)
    p = info["width"]
    halves = fit["halves"]
    require(len(halves) == 2 and fit["fold"] == ancestor["fold"] and len(fit["training"]) == 64,
            "Group assignments")
    for h, prev in zip(halves, ancestor["traces"], strict=True):
        lim = baseline.grid(p)
        n = len(lim)
        require(all(h[k] == prev[k] for k in ("stop", "calibrate", "groups"))
                and h["budgets"] == lim and len(h["paths"]) == 6 and len(h["center"]) == n
                and set(h["fits"]) == set(l.METHODS), "Calibration roles")
        order = sorted(range(p), key=lambda j: (-h["mass"][j], j))
        require([order.index(j)+1 for j in range(p)] == h["rank"], "Field order")
        for path in h["paths"]:
            best = 0
            for i, value in enumerate(path["curve"]):
                require(0 <= value < float("inf") and i-best <= 50, "Loss or patience")
                if value < path["curve"][best]:
                    best = i
            require(best+1 == path["kept"] and len(path["curve"]) == min(l.CAP, best+51), "Prefix")
        for k, s in h["fits"].items():
            w, blocks = s["weights"], s["blocks"]
            shift = (h["center"][-1]+s["b"]-sum(z*v for z, v in zip(h["center"], w, strict=True))
                     -sum(z*v for z, v in zip(s["center"], blocks, strict=True)))
            require(len(w) == n and len(blocks) == 3 and all(0 <= v < float("inf") for v in w+blocks)
                    and abs(shift-s["shift"]) < 1.e-9 and 0 <= s["compile_error"] <= 1.e-9
                    and 0 <= s["value"] <= s["start"]+1.e-7 and 0 <= s["gap"] < float("inf")
                    and abs(s["start"]-h["fits"]["tree"]["start"]) < 1.e-7
                    and s["effective"] == prev["solutions"]["loss"]["effective"]
                    and 0 <= s["steps"] <= 800, "Calibration solution")
            require((k != "tree" or not any(blocks)) and (k != "single" or blocks[1] == 0.)
                    and s["value"] <= h["fits"]["tree"]["value"]+s["gap"]+1.e-7, "Nested calibration")
    nums = [max(h["paths"][i]["kept"] for h in halves) for i in range(6)]
    require(fit["deployed"] == sum(nums) and [s["trees"] for s in fit["structure"]] == nums
            and all(len(s["hash"]) == 64 for s in fit["structure"])
            and set(fit["outputs"]) == set(l.METHODS), "Tree sizes")
    for o in fit["outputs"].values():
        require(len(o["trees"]) == 6 and 0 <= o["merge"] <= 1.e-9
                and all(len(v) == 64 for v in [o["validation"], o["tables"], *o["trees"]]), "Merged output")


def fits():
    require(l.hash_file(l.PLAN) == PROTOCOL, "Study protocol")
    meta = l.locked()
    doc, prior = baseline.fits()
    require(doc["meta"] == meta and len(meta) == 23, "Source drift")
    for arm, count in (("native", 207), ("crest", 69)):
        record = dict(jobs=count, evaluations=l.hash_file(l.OLD/f"{arm}_evaluations.jsonl"),
                      source=l.hash_file("research/crest260/run.py"), lock=l.hash_file(l.OLD/"lock.json"))
        require((l.OLD/f"{arm}_replay.json").read_bytes() == l.encode(record), "Prior replay mismatch")
    rows = l.read(l.FIT)
    require(list(rows) == l.keys(meta), "Expected all validation records")
    for (t, j), row in rows.items():
        require(row["cpu"] >= 0, "Training time")
        inspect_fit(row["fit"], meta[t][j], prior[t, j, "crest"]["fit"])
    return doc, prior, rows
