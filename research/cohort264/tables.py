"""Reconstruct all comparisons from the two public ledgers without model packages."""
from statistics import mean

from research.cohort264 import checks, ledger as l
from research.cohort264.ledger import require
from research.crest260.tables import compare_games
from research.energy255.tables import compare, holm, to_csv, sign_p
from research.external263.tables import fold_metrics, ROWS, ATTR, QUALITY, CONSTANT, EXTRA

PANELS = ("all", "repeated", "variable", "equal", "singleton", "grouped", "temporal")


def sources(meta):
    return dict(all=tuple(meta), repeated=l.ACTIVE, variable=l.VARIABLE, equal=("mice", "parkinson"),
                singleton=tuple(t for t in meta if t not in l.ACTIVE), grouped=l.prev.GROUPED,
                temporal=l.prev.TEMPORAL)


def matched(task, method):
    """Return whether a score is from 263 and its actual fit and result names."""
    if method.startswith("row_") and method != "row_local":
        return True, method[4:], method[4:]
    if method in l.LIBS:
        return task not in l.VARIABLE, method, method
    if method == "weave_bare":
        return True, "weave", "bare"
    if method == "weave" or (method == "balanced" and task not in l.VARIABLE):
        return True, "weave", "weave"
    if method == "bare":
        return False, "cohort", "bare"
    if task not in l.ACTIVE or (method == "row_local" and task not in l.VARIABLE):
        return False, "cohort", "cohort"
    return False, method, method


def evaluate(doc):
    records, old = l.read(l.EVAL), l.read(l.prev.EVAL)
    require(list(records) == l.keys(doc["meta"]), "New score coverage")
    for (t, j, m), v in records.items():
        p = old[t, j, "weave"]
        require(all(p[k] == v[k] for k in ("queries", "distinct_ids")), "Query changed")
        expected = [m, "bare"] if m == "cohort" else [m]
        require(set(v["results"]) == set(expected), "Result set")
        for mode, r in v["results"].items():
            require((r["game"] is not None) == (mode in l.PRIMARY and t in l.ACTIVE), "Game coverage")
            if m == "replica" or t not in l.ACTIVE:
                baseline = "bare" if mode == "bare" else "weave"
                require(r["score"] == p["results"][baseline]["score"], "Prediction drift")
    folds, games = [], []
    for t, settings in doc["meta"].items():
        for j, info in enumerate(settings):
            p = info["width"]
            previous = old[t, j, "weave"]["results"]["weave"]["game"]
            for m in l.METHODS:
                reused, arm, mode = matched(t, m)
                r = (old if reused else records)[t, j, arm]["results"][mode]
                row = fold_metrics(t, j, m, info, r["score"])
                row.update(source=263 if reused else 264, arm=arm, variant=mode)
                if m in l.PRIMARY or m == "weave":
                    game = previous if m == "cohort" and t not in l.ACTIVE else r["game"]
                    require(game["design"] == previous["design"], "Unmatched game")
                    values = compare_games(game, p, m in ("cohort", "weave"))
                    games.append(dict(task=t, fold=j, method=m, fields=p, kind=game["kind"],
                                      source=263 if reused or game is previous else 264,
                                      error=game["error"], mae=game["mae"], cross=game["cross"], **values))
                    row.update(values)
                else:
                    row.update(dict.fromkeys(ATTR, ""))
                folds.append(row)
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


def paired(deltas):
    if len(deltas) > 2:
        return compare(deltas)
    a, b = sorted(deltas)
    wins = sum(d < -1.e-12 for d in deltas)
    losses = sum(d > 1.e-12 for d in deltas)
    return dict(delta=mean(deltas), median=mean(deltas), wins=wins, ties=2-wins-losses,
                losses=losses, p=sign_p(wins, losses), low1=a, high1=b, low2="", high2="")


def comparisons(meta, stats):
    items, pairs = [], []
    for name, sources_ in sources(meta).items():
        def sample(m, k):
            return [stats[t, m][k] for t in sources_]

        for m in l.METHODS:
            items.append(dict(panel=name, tasks=len(sources_), method=m,
                              **{k: average(sample(m, k)) for k in (*QUALITY, *ROWS, *ATTR)}))
        for metric in ("loss", "row_loss"):
            own = sample("cohort", metric)
            details = {m: paired([a-b for a, b in zip(own, sample(m, metric), strict=True)])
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
        resources.append(dict(task=t, fold=j, method=m, cpu=v["cpu"]*1.e-9, evaluated=evaluated,
                              retained_both=retained, deployed=fit.get("deployed", retained),
                              cap_hits=sum(len(p["curve"]) == l.CAP for z in traces for p in z["paths"])))
        for i, h in enumerate(traces):
            prefix = dict(task=t, fold=j, half=i, n=h["calibrate"], groups=h["groups"])
            if m in l.LIBS:
                calibration.append(dict(**prefix, method=m, effective=h["effective"], full=h["w"],
                    restricted=0., main=0., joint=0., frequency=0., b=h["b"],
                    start=h["start"], value=h["value"], gap=h["gap"], compile_error="", merge_error=""))
            else:
                for k, s in h["fits"].items():
                    name = m if k == "strand" else m+"_bare"
                    calibration.append(dict(**prefix, method=name, effective=s["effective"],
                        full=s["weights"][-1], restricted=sum(s["weights"][:-1]),
                        main=s["blocks"][0], joint=s["blocks"][1], frequency=s["blocks"][2],
                        b=s["b"], start=s["start"], value=s["value"], gap=s["gap"],
                        compile_error=s["compile_error"], merge_error=fit["outputs"][k]["merge"]))
        if m not in l.LIBS:
            trees = fit["structure"]
            growth.append(dict(task=t, fold=j, method=m, minimum=min(q["minimum"] for q in trees),
                **{k: sum(q[k] for q in trees) for k in ("trees", "nodes", "selected", "multiple", "resumed",
                         "amount", "reduced", "raw", "adjusted", "before", "after")}))
    return resources, calibration, growth


def build():
    doc, fits = checks.fits()
    folds, games = evaluate(doc)
    rows = by_task(doc["meta"], folds)
    items, pairs = comparisons(doc["meta"], rows)
    resources, calibration, growth = training(fits)
    mechanism = []
    for t, info in doc["meta"].items():
        own = rows[t, "cohort"]

        def loss(m):
            return rows[t, m]["loss"]

        records = [r for r in growth if r["task"] == t and r["method"] == "cohort"]

        def ratio(a, b):
            den = sum(q[b] for q in records)
            return sum(q[a] for q in records)/den if den else ""

        mechanism.append(dict(task=t, repeated=int(t in l.ACTIVE), fields=info[0]["width"],
            rows=own["rows"], units=own["units"], cohort=own["loss"],
            **{"vs_"+m: loss("cohort")-loss(m) for m in l.METHODS[1:]},
            weighting=loss("balanced")-loss("weave"), local_unweighted=loss("row_local")-loss("weave"),
            interaction=loss("cohort")-loss("balanced")-loss("row_local")+loss("weave"),
            **{"mass90_vs_"+m: own["mass90"]-rows[t, m]["mass90"] for m in l.LIBS},
            **{"fixed10_vs_"+m: own["fixed10"]-rows[t, m]["fixed10"] for m in l.LIBS},
            alpha=ratio("amount", "nodes"), reduced=ratio("reduced", "nodes"),
            retained=ratio("adjusted", "raw"), minimum=min(q["minimum"] for q in records)))
    return {f"{name}.csv": to_csv(items) for name, items in dict(
        folds=folds, by_task=list(rows.values()), games=games, calibration=calibration, resources=resources,
        mechanism=mechanism, growth=growth, summary=items, paired=pairs).items()}


if __name__ == "__main__":
    for name, payload in build().items():
        l.save(l.OUT/name, payload)
        print(name, l.hash_file(l.OUT/name))
