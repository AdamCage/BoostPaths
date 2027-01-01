"""Verify the paired fits, early stopping, compilation and nominal optimization gaps."""
import json
from math import isfinite

from research.crest260 import ledger as l
from research.crest260.ledger import require
from research.energy255.ledger import validate as validate_native


def grid(p):
    rows = []
    r = 1
    while True:
        rows.extend([r, h] for h in sorted({1, 2, 3, min(8, r)}) if h <= min(8, r))
        if r == p:
            return rows
        r = min(2*r, p)


def protocol():
    doc = l.plan()
    require(l.hash_file(l.PLAN) == "874c6865d84498328fddd230f2a9e1a6dc08d089c5980c829e3be6dd20e8d4b6",
            "Wrong protocol")
    runner = l.OUT/"runner.json"
    frozen = dict(protocol=l.hash_file(l.PLAN), source="184a76eccbc6620fa651ee73732c9b7ed886a3351c0c04ada055e57393753932")
    require(runner.read_bytes() == l.encode(frozen) and
            l.hash_file("research/crest260/run.py") == frozen["source"], "Runner changed")
    old = json.loads((l.OLD/"libraries_protocol.json").read_bytes())["grid"]
    solo = json.loads((l.OLD/"sieve_protocol.json").read_bytes())["grid"]
    require(len(doc["meta"]) == 23 and sum(d["n"][2] for v in doc["meta"].values()
            for d in v) == 331189, "Panel")
    for t, j, m in l.keys(doc, "crest"):
        methods = doc["grid"][t][j]
        expected = old[t][j]
        for k, configs in expected.items():
            for i, config in enumerate(configs):
                config["random_seed" if k == "catboost" else "seed"] = l.SEED+i
        require(methods == dict(expected, crest=solo[t][j]["solo"]) and
                all(len(v) == 6 for v in methods.values()), "Registered model settings")
    return doc


def bound(s, v):
    start, value, low, gap = (s[k] for k in ("start", "value", "lower", "gap"))
    require(all(isfinite(x) for x in (start, value, low, gap, s["b"])) and
            start >= value >= 0. and low <= value+1.e-7 and gap == max(0., value-low) and
            0 <= s["loops"] <= 24 and s["calls"] >= s["loops"] and
            1. <= s["effective"] <= v["groups"]+1.e-10, "Optimization certificate")


def inspect(trace, p):
    limits = grid(p)
    q = len(limits)
    mass = trace["mass"]
    ordered = sorted(range(p), key=lambda i: (-mass[i], i))
    require(len(mass) == p and all(0. <= v < float("inf") for v in mass)
            and trace["rank"] == [ordered.index(i)+1 for i in range(p)]
            and trace["budgets"] == limits and len(trace["center"]) == q
            and all(isfinite(x) for x in trace["center"]) and trace["queries"] == 128
            and 0 <= trace["attribution_error"] < 1.e-8, "Fields or expansion")
    for path in trace["paths"]:
        best = 0
        for i, value in enumerate(path["curve"]):
            require(0 <= value < float("inf") and i-best <= 50, "Patience")
            if value < path["curve"][best]:
                best = i
        require(best+1 == path["kept"] and len(path["curve"]) == min(l.CAP, best+51), "Best prefix")
    center = trace["center"]
    sols = trace["solutions"]
    require(set(sols) == set(l.POLICIES), "Controls")
    for mode, s in sols.items():
        w = s["weights"]
        require(len(w) == q and all(0 <= v < float("inf") for v in w)
                and 0 <= s["compile_error"] <= 1.e-9 and 0 <= s["margin"] <= s["robust"] <= 128
                and s["tail"] >= -1.e-10 and
                abs(center[-1]+s["b"]-sum(a*b for a, b in zip(w, center))-s["shift"]) < 1.e-10,
                "Invalid calibration")
        if mode in ("scale", "base"):
            require(not any(w[:-1]), "Inactive budgets")
        if mode == "base":
            require(w[-1] == 1 and s["b"] == 0., "Base weights")
        else:
            bound(s, trace)
            require(s["effective"] == sols["crest"]["effective"], "Effective count")
    require(abs(sols["loss"]["start"]-sols["scale"]["start"]) < 1.e-7
            and sols["crest"]["start"] >= sols["loss"]["start"]-1.e-7
            and sols["loss"]["lower"] <= min(sols["scale"]["value"], sols["crest"]["value"])+1.e-7,
            "Nested feasible sets")


def validate(arm, doc, rows):
    require(list(rows) == l.keys(doc, arm), "Study coverage")
    for key, row in rows.items():
        t, j, m = key
        fit = row["fit"]
        info = doc["meta"][t][j]
        halves = fit["traces"]
        require(len(halves) == 2 and row["cpu"] >= 0 and len(fit["fold"]) == 64
                and sum(v["groups"] for v in halves) <= info["groups"][1], "Splits or clock")
        for i, v in enumerate(halves):
            require(1 <= v["groups"] <= v["calibrate"] == halves[1-i]["stop"]
                    and v["calibrate"]+v["stop"] == info["n"][1] and len(v["paths"]) == 6,
                    "Validation role count")
            if m == "crest":
                inspect(v, info["width"])
            else:
                validate_native(dict(key=key, clocks=[], paths=v["paths"]), doc["grid"][t][j][m])
                require(isfinite(v["mu"]) and 0 <= v["w"] < float("inf") and len(v["digest"]) == 64,
                        "Native calibration")
                bound(v, v)
        if m != "crest":
            continue
        require(set(fit["error"]) == set(fit["values"]) == set(l.POLICIES)
                and all(0 <= e < 1.e-9 for e in fit["error"].values()) and len(fit["structure"]) == 6
                and all(len(v) == 6 and all(len(h) == 64 for h in v) for v in fit["values"].values()),
                "Merge agreement")
        counts = [max(h["paths"][i]["kept"] for h in halves) for i in range(6)]
        require(all(len(s["hash"]) == 64 for s in fit["structure"]) and fit["deployed"] == sum(counts)
                and counts == [s["trees"] for s in fit["structure"]], "Merged path sizes")


def fits():
    doc = protocol()
    l.verify_lock()
    native, crest = (l.read(l.validation(a)) for a in ("native", "crest"))
    validate("native", doc, native)
    validate("crest", doc, crest)
    for (task, j, m), v in native.items():
        target = crest[task, j, "crest"]["fit"]
        require(v["fit"]["fold"] == target["fold"], "Assignment hash")
        for t, e in zip(v["fit"]["traces"], target["traces"], strict=True):
            require(t["stop"] == e["stop"] and t["groups"] == e["groups"]
                    and t["effective"] == e["solutions"]["crest"]["effective"], "Matched roles")
    return doc, {**native, **crest}
