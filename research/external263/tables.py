"""Reconstruct the external comparison from the validation and evaluation ledgers."""
from math import isclose
from statistics import mean

from research.crest260.tables import compare_games, EXACT
from research.energy255.tables import compare, holm, scores, to_csv
from research.external263 import checks, ledger as l
from research.external263.ledger import require
from research.relay259.tables import DISPLAY

REPEATED = ("parkinson", "mice", "musk", "circor")
CONSTANT = ("parkinson", "mice", "musk")
QUALITY = ("loss", "brier", "auc")
ROWS = tuple("row_"+k for k in QUALITY)
ATTR = (*DISPLAY, *EXACT)
EXTRA = ("pooled_loss", "equal_block_loss", "series9", "series10")
GROWTH = ("nodes", "selected", "multiple", "deferred", "resumed", "fused", "before", "after")


def fold_metrics(t, j, name, info, score):
    n = info["n"][2]
    count = info["units"][2] if t in REPEATED else n
    require(score["rows"] == n and score["units"] == count, "Evaluation weighting")
    primary = scores(score)
    row = {k: score[k] for k in ROWS}
    require(0 <= row["row_loss"] < float("inf") and 0 <= row["row_brier"] <= 1
            and 0 <= row["row_auc"] <= 1, "Row scores")
    if t not in ("musk", "circor"):
        require(all(isclose(row["row_"+k], primary[k], abs_tol=1.e-12) for k in QUALITY), "Uniform units")
    out = dict(task=t, fold=j, method=name, rows=n, units=count, **primary, **row, **dict.fromkeys(EXTRA, ""))
    if t in CONSTANT:
        require(0 <= score["pooled_loss"] <= score["loss"]+1.e-10, "Jensen inequality")
        out["pooled_loss"] = score["pooled_loss"]
    if t in l.TEMPORAL:
        require(0 <= score["equal_block_loss"] < float("inf"), "Block loss")
        out["equal_block_loss"] = score["equal_block_loss"]
    if t == "gas":
        a, b = score["series_loss"]["9"], score["series_loss"]["10"]
        require(min(a, b) >= 0 and isclose(.5*(a+b), out["equal_block_loss"], abs_tol=1.e-12), "Series loss")
        out.update(series9=a, series10=b)
    return out


def evaluate(doc):
    records = l.read(l.EVAL)
    require(list(records) == l.keys(doc["meta"]), "Evaluation coverage")
    folds, games, designs = [], [], {}
    for (t, j, m), v in records.items():
        info = doc["meta"][t][j]
        p = info["width"]
        expected = {m, {"weave": "bare", "strand": "tree"}.get(m, "plain_"+m)}
        require(set(v["results"]) == expected and len(v["queries"]) == 64, "Missing control or queries")
        if t in REPEATED:
            require(v["distinct_ids"] == min(32, info["units"][2]), "Distinct test subjects")
        for k in sorted(expected, key=lambda name: name != m):
            item = v["results"][k]
            r = fold_metrics(t, j, k, info, item["score"])
            game = item["game"]
            if k in l.PRIMARY:
                design = game["design"], v["queries"], v["distinct_ids"]
                require(design == designs.setdefault((t, j), design), "Different games for different methods")
                values = compare_games(game, p, k == "weave")
                games.append(dict(task=t, fold=j, method=k, kind=game["kind"], fields=p,
                                  query_ids=v["distinct_ids"], error=game["error"],
                                  mae=game["mae"], cross=game["cross"], **values))
                r.update(values)
            else:
                require(game is None and v["queries"] == designs[t, j][1], "Different control queries")
                r.update(dict.fromkeys(ATTR, ""))
            folds.append(r)
    return folds, games


def average(values):
    data = list(values)
    return mean(data) if all(v != "" for v in data) else ""


def by_task(meta, folds):
    out = {}
    for t, panels in meta.items():
        for m in l.METHODS:
            rows = [r for r in folds if r["task"] == t and r["method"] == m]
            require(len(rows) == len(panels), "Incomplete task")
            n = sum(r["units"] for r in rows)
            out[t, m] = dict(task=t, method=m, rows=sum(r["rows"] for r in rows), units=n,
                **{k: sum(r[k]*r["units"] for r in rows)/n for k in QUALITY},
                **{k: average(r[k] for r in rows) for k in (*ROWS, *ATTR)},
                pooled_loss=sum(r["pooled_loss"]*r["units"] for r in rows)/n if t in CONSTANT else "",
                **{k: rows[0][k] for k in EXTRA[1:]})
    return out


def comparisons(tasks, stats):
    """Treat the Toronto pair as one equally weighted vote in a separate sensitivity run."""
    items, pairs = [], []
    city = ("ttc", "shelter")
    rest = [t for t in tasks if t not in city]
    panels = dict(all=list(tasks), temporal=list(l.TEMPORAL), grouped=list(l.GROUPED),
                  exact=[t for t in tasks if tasks[t][0]["width"] <= 10],
                  wide=[t for t in tasks if tasks[t][0]["width"] > 10],
                  no_toronto=rest, toronto_once=rest+[city])
    for name, sources in panels.items():
        def sample(m, k):
            return [average(stats[t, m][k] for t in src) if isinstance(src, tuple) else stats[src, m][k]
                    for src in sources]

        for m in l.METHODS:
            items.append(dict(panel=name, tasks=len(sources), method=m,
                              **{k: average(sample(m, k)) for k in (*QUALITY, *ROWS, *ATTR)}))
        for metric in ("loss", "row_loss"):
            own = sample("weave", metric)
            details = {m: compare([a-b for a, b in zip(own, sample(m, metric), strict=True)])
                       for m in l.METHODS[1:]}
            adj = holm({m: details[m]["p"] for m in l.LIBS}) if (name, metric) == ("all", "loss") else {}
            for m, result in details.items():
                pairs.append(dict(panel=name, metric=metric, rival=m, **result, holm3=adj.get(m, "")))
    return items, pairs


def training(fits):
    resources, calibration, growth = [], [], []
    for (t, j, m), v in fits.items():
        fit = v["fit"]
        traces = fit["traces"] if m in l.LIBS else fit["halves"]
        retained = sum(p["kept"] for z in traces for p in z["paths"])
        evaluated = sum(len(p["curve"]) for z in traces for p in z["paths"])
        resources.append(dict(task=t, fold=j, method=m, cpu=v["cpu"]*1.e-9,
                              evaluated=evaluated, retained_both=retained, deployed=fit.get("deployed", retained),
                              cap_hits=sum(len(p["curve"]) == l.CAP for z in traces for p in z["paths"])))
        for i, h in enumerate(traces):
            prefix = dict(task=t, fold=j, half=i, n=h["calibrate"], groups=h["groups"])
            if m in l.LIBS:
                calibration.append(dict(**prefix, method=m, effective=h["effective"], full=h["w"],
                    restricted=0., main=0., joint=0., frequency=0., b=h["b"],
                    start=h["start"], value=h["value"], gap=h["gap"], compile_error="", merge_error=""))
            else:
                for k, s in h["fits"].items():
                    name = m if k == "strand" else ("bare" if m == "weave" else "tree")
                    calibration.append(dict(**prefix, method=name, effective=s["effective"],
                        full=s["weights"][-1], restricted=sum(s["weights"][:-1]),
                        main=s["blocks"][0], joint=s["blocks"][1], frequency=s["blocks"][2],
                        b=s["b"], start=s["start"], value=s["value"], gap=s["gap"],
                        compile_error=s["compile_error"], merge_error=fit["outputs"][k]["merge"]))
        if m == "weave":
            deep = fit["structure"][:2]
            bank = fit["dictionary"]
            sol = bank["fits"]["strand"]
            comp, logit = sol["components"], sol["logistic"]
            growth.append(dict(task=t, fold=j, dictionary=len(bank["columns"]), active=comp["active"],
                cells=logit["cells"], component_gap=comp["gap"], logistic_gap=logit["gap"],
                logistic_steps=logit["steps"], **{k: sum(q[k] for q in fit["structure"]) for k in GROWTH[:5]},
                **{"deep_"+k: sum(q[k] for q in deep) for k in GROWTH}))
    return resources, calibration, growth


def build():
    doc, fits = checks.fits()
    folds, games = evaluate(doc)
    rows = by_task(doc["meta"], folds)
    items, pairs = comparisons(doc["meta"], rows)
    resources, calibration, growth = training(fits)
    mechanism = []
    for t, info in doc["meta"].items():
        own = rows[t, "weave"]
        def loss(m):
            return rows[t, m]["loss"]

        records = [r for r in growth if r["task"] == t]

        def ratio(a, b):
            den = sum(q[b] for q in records)
            return sum(q[a] for q in records)/den if den else ""

        mechanism.append(dict(task=t, panel="temporal" if t in l.TEMPORAL else "grouped",
            fields=info[0]["width"], rows=own["rows"], units=own["units"], weave=own["loss"],
            **{"vs_"+m: loss("weave")-loss(m) for m in l.METHODS[1:]},
            bare_vs_tree=loss("bare")-loss("tree"), strand_vs_tree=loss("strand")-loss("tree"),
            interaction=loss("weave")-loss("bare")-loss("strand")+loss("tree"),
            **{"row_vs_"+m: own["row_loss"]-rows[t, m]["row_loss"] for m in l.LIBS},
            **{"mass90_vs_"+m: own["mass90"]-rows[t, m]["mass90"] for m in l.LIBS},
            **{"fixed10_vs_"+m: own["fixed10"]-rows[t, m]["fixed10"] for m in l.LIBS},
            active=mean(r["active"] for r in records), resumed_fraction=ratio("resumed", "nodes"),
            deep_fused=ratio("deep_fused", "deep_multiple"), deep_retained=ratio("deep_after", "deep_before")))
    return {f"{name}.csv": to_csv(items) for name, items in dict(
        folds=folds, by_task=list(rows.values()), games=games, calibration=calibration, resources=resources,
        mechanism=mechanism, growth=growth, summary=items, paired=pairs).items()}


if __name__ == "__main__":
    for name, payload in build().items():
        l.save(l.OUT/name, payload)
        print(name, l.hash_file(l.OUT/name))
