"""Audit training and validation summaries without numerical libraries or input data."""
from math import isfinite, sqrt

from research.crest260 import checks as old
from research.energy255.ledger import validate as validate_native
from research.external263 import ledger as l
from research.external263.ledger import require
from research.weave262.checks import growth

PROTOCOL = "7c97a2829a993e85e4f24595def8f1e404d3fd0eb2877977ee57b5aa9f327d0e"
FAMILY = ("strand", "tree")


def source(doc):
    require(l.hash_file(l.PLAN) == PROTOCOL, "Unexpected grid")
    require(len(l.keys(doc["meta"])) == 105 and doc["grid"].keys() == doc["meta"].keys(), "Roster")
    total = 0
    for t, folds in doc["meta"].items():
        for info, grid in zip(folds, doc["grid"][t], strict=True):
            p = info["width"]
            total += info["n"][2]
            require(p == len(info["fields"]) and p >= 2 and info["groups_x"] == list(range(p))
                    and all(v == [0, 0] for v in info["overlap32"].values())
                    and len(info["sha256"]) == len(set(info["sha256"])) == 3, "Disjoint roles")
            for n, pos, groups, units in zip(info["n"], info["positive"], info["groups"],
                                             info["units"], strict=True):
                require(0 < pos < n and n >= 32 and 1 <= units <= n and 2 <= groups <= n, "Role size")
            require(set(grid) == set(l.ARMS) and all(len(v) == 6 for v in grid.values()), "Settings")
            for m, configs in grid.items():
                key = "random_seed" if m == "catboost" else "seed" if m in l.LIBS else "random_state"
                require(all(c[key] == l.SEED+i for i, c in enumerate(configs)), "Seeds")
    require(total == 36927, "Test coverage")


def dictionary(bank, info):
    p, columns, norms = info["width"], bank["columns"], bank["norms"]
    require(len(columns) == len(norms) == len(bank["rhs"]) and set(bank["fits"]) == {"strand"}
            and all(0 <= v < float("inf") for v in norms) and all(isfinite(x) for x in bank["rhs"])
            and 3 <= bank["groups"] <= info["groups"][0] and 0 < bank["prior"] < 1, "Dictionary")
    result = bank["fits"]["strand"]
    comp, logit = result["components"], result["logistic"]
    active, cells, eligible = 0, 0, 0
    for (fields, block, size), q, coef in zip(columns, norms, result["theta"], strict=True):
        require(sorted(set(fields)) == fields and 1 <= len(fields) <= 3 and 0 <= fields[0] <= fields[-1] < p
                and block in (2, int(len(fields) > 1)) and size >= 2
                and 0 <= coef < float("inf"), "Dictionary item")
        if sqrt(q) > 1.e-3:
            eligible += 1
        else:
            require(coef == 0., "Excluded match")
        if coef:
            active += 1
            cells += size
    require(active == comp["active"] and eligible == comp["eligible"] and logit["cells"] == cells
            and comp["charge"] == 2.5*sqrt(2.)*bank["prior"]*(1.-bank["prior"])
            and comp["value"] <= 1.e-8 and 0 <= logit["value"] <= logit["start"]+1.e-8
            and 0 <= logit["steps"] <= 500 and isfinite(logit["intercept"])
            and all(0 <= r["gap"] < float("inf") for r in (comp, logit)), "Table fit")


def paths(fit, info, ancestor):
    dictionary(fit["dictionary"], info)
    p = info["width"]
    halves = fit["halves"]
    require(len(halves) == 2 and fit["fold"] == ancestor["fold"] and len(fit["training"]) == 64,
            "Group assignments")
    for h, prev in zip(halves, ancestor["traces"], strict=True):
        lim = old.grid(p)
        n = len(lim)
        require(all(h[k] == prev[k] for k in ("stop", "calibrate", "groups"))
                and h["budgets"] == lim and len(h["paths"]) == 6 and len(h["center"]) == n
                and set(h["fits"]) == set(FAMILY), "Calibration roles")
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
                    and s["effective"] == prev["effective"]
                    and 0 <= s["steps"] <= 800, "Calibration solution")
            require((k != "tree" or not any(blocks))
                    and s["value"] <= h["fits"]["tree"]["value"]+s["gap"]+1.e-7, "Nested calibration")
    nums = [max(h["paths"][i]["kept"] for h in halves) for i in range(6)]
    require(fit["deployed"] == sum(nums) and [s["trees"] for s in fit["structure"]] == nums
            and all(len(s["hash"]) == 64 for s in fit["structure"])
            and set(fit["outputs"]) == set(FAMILY), "Tree sizes")
    for o in fit["outputs"].values():
        require(len(o["trees"]) == 6 and 0 <= o["merge"] <= 1.e-9
                and all(len(v) == 64 for v in [o["validation"], o["tables"], *o["trees"]]), "Merged output")


def fits():
    doc = l.locked()
    source(doc)
    rows = l.read(l.FIT)
    meta = doc["meta"]
    require(list(rows) == l.keys(meta), "Expected all validation records")
    for key, row in rows.items():
        t, j, m = key
        fit, base = row["fit"], rows[t, j, "catboost"]["fit"]
        info = meta[t][j]
        grid = doc["grid"][t][j][m]
        require(row["cpu"] >= 0 and fit["fold"] == base["fold"] and len(fit["fold"]) == 64, "Assignment")
        if m in l.LIBS:
            traces = fit["traces"]
            require(len(traces) == 2 and sum(t["groups"] for t in traces) <= info["groups"][1], "Splits")
            for i, (v, parent) in enumerate(zip(traces, base["traces"], strict=True)):
                require(1 <= v["groups"] <= v["calibrate"] == traces[1-i]["stop"]
                        and v["calibrate"]+v["stop"] == info["n"][1] and len(v["paths"]) == 6
                        and all(v[s] == parent[s] for s in ("stop", "calibrate", "groups", "effective"))
                        and isfinite(v["mu"]) and 0 <= v["w"] < float("inf") and len(v["digest"]) == 64,
                        "Native calibration")
                validate_native(dict(key=key, clocks=[], paths=v["paths"]), grid)
                old.bound(v, v)
        else:
            paths(fit, info, base)
            if m == "weave":
                prev = rows[t, j, "strand"]["fit"]
                require(fit["training"] == prev["training"] and fit["dictionary"] == prev["dictionary"]
                        and all(fit["outputs"][mode]["tables"] == prev["outputs"][mode]["tables"]
                                for mode in FAMILY), "Training tables differ")
                for tree, params in zip(fit["structure"], grid, strict=True):
                    growth(tree, params)
    return doc, rows
