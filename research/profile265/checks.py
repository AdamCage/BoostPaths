"""Audit training and validation without numerical dependencies or source rows."""
from math import isfinite

from research.crest260 import checks as baseline
from research.weave262 import checks as parent
from research.profile265 import ledger as l
from research.profile265.ledger import require

PROTOCOL = "f2c62a688e70a3842be3d6061f5b0e89d7e4536660e2c2cda14a4be2e883fe6a"


def growth(row, params):
    n, m = row["selected"], row["multiple"]
    require(0 <= m <= n <= params["max_depth"]*row["trees"] and n+m <= row["nodes"]
            and 0 <= row["resumed"] <= row["nodes"] and len(row["levels"]) == 64
            and len(row["updates"]) == 64 and abs(row["slope"]) <= row["variation"]+1.e-10
            and 0 <= row["maximum"] < 1 and 0 <= row["coupling"] <= n*row["maximum"]+1.e-9
            and 0 <= row["extra"] <= row["gain"]+1.e-9 < float("inf"), "Growth summary")
    for mode in ("after", "residual"):
        require(0 <= row["field_"+mode] <= row["cut_"+mode] <= n, "Same-state comparisons")
        if params["strategy"] != "profile":
            require(row["extra"] == row["cut_"+mode] == 0, "Control diagnostics")


def split(record, size, groups):
    a = record["records"]
    require(len(a) == 5 and groups >= 5 and len(record["partition"]) == len(record["signal"]) == 64
            and abs(record["mean"]) <= record["rms"]+1.e-9 and sum(r["held"] for r in a) == size,
            "Incomplete cross-fit")
    for k, r in enumerate(a):
        require(r["fold"] == k and 0 < r["held"] == size-r["train"]
                and r["groups"] == groups-len(range(k, groups, 5))
                and isfinite(r["center"]) and r["terms"] >= 0
                and (not r["fallback"] or r["center"] == r["terms"] == 0), "Cross-fit roles")


def inspect_fit(fit, info, ancestor, grid, arm):
    for k in ("dictionary", "fold", "training"):
        require(fit[k] == ancestor[k], "Changed groups or training dictionary")
    policies = {"bundle", "late", "tree"} if arm == "profile" else {"bundle"}
    require(set(fit["outputs"]) == policies and len(fit["halves"]) == 2, "Readout policies")
    split(fit["crossfit"], info["n"][0], fit["dictionary"]["groups"])
    for k, output in fit["outputs"].items():
        name = "tree" if k == "tree" else "strand"
        require(output["tables"] == ancestor["outputs"][name]["tables"]
                and len(output["trees"]) == 6 and 0 <= output["merge"] <= 1.e-9
                and all(len(v) == 64 for v in [output["validation"], *output["trees"]]), "Merged output")
    p, halves = info["width"], fit["halves"]
    for h, prev in zip(halves, ancestor["halves"], strict=True):
        lim = baseline.grid(p)
        n = len(lim)
        require(all(h[k] == prev[k] for k in ("stop", "calibrate", "groups"))
                and h["budgets"] == lim and len(h["paths"]) == 6 and len(h["center"]) == n
                and set(h["fits"]) == policies, "Calibration roles")
        order = sorted(range(p), key=lambda j: (-h["mass"][j], j))
        require([order.index(j)+1 for j in range(p)] == h["rank"], "Field order")
        for path in h["paths"]:
            best = 0
            for i, value in enumerate(path["curve"]):
                require(0 <= value < float("inf") and i-best <= 50, "Loss or patience")
                if value < path["curve"][best]:
                    best = i
            require(best+1 == path["kept"] and len(path["curve"]) == min(l.CAP, best+51), "Prefix")
        require(abs(h["beta"]-sum(x["slope"] for x in h["paths"])/6) < 1.e-10, "Mean slope")
        for k, s in h["fits"].items():
            w, blocks, corr = s["weights"], s["blocks"], s["correction"]
            u = h["beta"]*sum(w) if k == "bundle" else 0.
            require(len(w) == n and len(blocks) == len(corr) == 3 and
                    all(abs(x-y-u) < 1.e-9 for x, y in zip(blocks, corr, strict=True))
                    and all(0 <= v < float("inf") for v in w+corr), "Calibration weights")
            shift = (h["center"][-1]+s["b"]-sum(z*v for z, v in zip(h["center"], w, strict=True))
                     -sum(z*v for z, v in zip(s["center"], blocks, strict=True)))
            require(abs(shift-s["shift"]) < 1.e-9 and 0 <= s["compile_error"] <= 1.e-9
                    and 0 <= s["value"] <= s["start"]+1.e-7 and 0 <= s["gap"] < float("inf")
                    and s["effective"] == prev["fits"]["strand"]["effective"]
                    and 0 <= s["steps"] <= 800, "Calibration solution")
            if k != "tree":
                require(s["center"] == prev["fits"]["strand"]["center"], "Full table center")
            else:
                require(not any(blocks) and not any(s["center"]), "Tables in tree-only control")
        if arm == "profile":
            a, b = h["fits"]["late"], h["fits"]["tree"]
            require(abs(a["start"]-b["start"]) < 1.e-7
                    and a["value"] <= b["value"]+a["gap"]+1.e-7, "Nested readouts")
    require(fit["deployed"] == sum(s["trees"] for s in fit["structure"]), "Tree count")
    for i, (row, params) in enumerate(zip(fit["structure"], grid, strict=True)):
        growth(row, params)
        path = max((h["paths"][i] for h in halves), key=lambda v: v["kept"])
        require(row["trees"] == path["kept"] and row["slope"] == path["slope"]
                and len(row["hash"]) == 64, "Retained tree or slope")


def fits():
    require(l.hash_file(l.PLAN) == PROTOCOL, "Study protocol")
    meta = l.locked()
    doc, _, _, ancestor = parent.fits()
    require(doc["meta"] == meta and len(meta) == 23, "Source drift")
    record = dict(jobs=69, evaluations=l.hash_file(l.PARENT/"evaluations.jsonl"),
                  lock=l.hash_file(l.PARENT/"lock.json"))
    require((l.PARENT/"replay.json").read_bytes() == l.encode(record), "Prior replay mismatch")
    rows = l.read(l.FIT)
    require(list(rows) == l.keys(meta), "Expected all validation records")
    grid = l.design()["grid"]
    for (t, j, arm), row in rows.items():
        fit = row["fit"]
        require(row["cpu"] >= 0 and fit["crossfit"] == rows[t, j, "profile"]["fit"]["crossfit"],
                "Different held signals or invalid time")
        inspect_fit(fit, meta[t][j], ancestor[t, j]["fit"]["defer"], grid[arm], arm)
    return doc, rows
