"""Check the frozen study, validation traces, inherited match tables and growth statistics."""
from math import isfinite

from research.crest260 import checks as baseline
from research.strand261 import checks as strand
from research.weave262 import ledger as l
from research.weave262.ledger import require

PROTOCOL = "f11792b560adfb0c5a61beb7a6a4571c0c1a411403f0c37d986e5297ba04ca8e"
FAMILY = ("strand", "tree")


def growth(row, params):
    n, m = row["selected"], row["multiple"]
    require(0 <= row["fused"] <= row["attenuated"] <= m <= n <= params["max_depth"]*row["trees"]
            and n+m <= row["nodes"] and 0 <= row["resumed"] <= min(row["deferred"], row["nodes"])
            and 0 <= row["after"] <= row["before"]+1.e-8 < float("inf") and len(row["levels"]) == 64,
            "Growth summary")
    if not params["defer"]:
        require(not row["deferred"], "Unexpected deferrals")
    if params["kappa"] == 0.:
        require(not row["attenuated"] and row["before"] == row["after"], "Unpenalized path")


def inspect_fit(fit, info, ancestor, parent, grid):
    bank = parent["dictionary"]
    require(fit["dictionary"] == dict(bank, fits={"strand": bank["fits"]["strand"]})
            and parent["training"] == fit["training"], "Different group or match table")
    for mode in FAMILY:
        require(fit["outputs"][mode]["tables"] == parent["outputs"][mode]["tables"], "Readout drift")
    for row, params in zip(fit["structure"], grid, strict=True):
        growth(row, params)
    p = info["width"]
    halves = fit["halves"]
    require(len(halves) == 2 and fit["fold"] == ancestor["fold"] and len(fit["training"]) == 64,
            "Group assignments")
    for h, prev in zip(halves, ancestor["traces"], strict=True):
        lim = baseline.grid(p)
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
                    and s["effective"] == prev["solutions"]["loss"]["effective"]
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
    require(l.hash_file(l.PLAN) == PROTOCOL, "Study protocol")
    meta = l.locked()
    doc, prior, parent = strand.fits()
    require(doc["meta"] == meta and len(meta) == 23, "Source drift")
    record = dict(jobs=69, evaluations=l.hash_file(l.PARENT/"evaluations.jsonl"),
                  lock=l.hash_file(l.PARENT/"lock.json"))
    require((l.PARENT/"replay.json").read_bytes() == l.encode(record), "Prior replay mismatch")
    rows = l.read(l.FIT)
    require(list(rows) == l.keys(meta), "Expected all validation records")
    grid = l.design()["grid"]
    for (t, j), row in rows.items():
        require(set(row["fit"]) == set(row["cpu"]) == set(l.ARMS) and min(row["cpu"].values()) >= 0,
                "Training variants")
        for arm, fit in row["fit"].items():
            inspect_fit(fit, meta[t][j], prior[t, j, "crest"]["fit"], parent[t, j]["fit"], grid[arm])
        for i in range(2, 6):
            require(row["fit"]["weave"]["structure"][i] == row["fit"]["defer"]["structure"][i],
                    "Different shallow trajectories")
    return doc, prior, parent, rows
