"""Reconstruct model comparisons, attribution metrics and calibration traces from public logs."""
from statistics import mean

from research.crest260 import checks, effects, ledger as l
from research.crest260.ledger import require
from research.energy255.tables import aggregate, compare, holm, scores, to_csv
from research.relay259.tables import display, DISPLAY

CURRENT = (*l.POLICIES, *l.LIBS, *("plain_"+m for m in l.LIBS))
PRIOR = (*l.LIBS, "solo", "sieve")
METHODS = (*CURRENT, *("old_"+m for m in PRIOR))
PRED = ("loss", "auc", "brier")
EXACT = tuple("exact_"+k for k in DISPLAY)
MEASURES = (*PRED, *DISPLAY)


def detail(doc, records):
    result = []
    for (t, j, m), v in records.items():
        fit = v["fit"]
        for side, tr in enumerate(fit["traces"]):
            if m == "crest":
                limits = tr["budgets"]
                for name, s in tr["solutions"].items():
                    w = s["weights"]
                    result.append(dict(task=t, fold=j, half=side, method=name,
                        n=tr["calibrate"], groups=tr["groups"],
                        effective=tr["solutions"]["crest"]["effective"], width=len(tr["mass"]),
                        options=len(w), active=sum(z > 1.e-9 for z in w), total=sum(w), full=w[-1],
                        restricted=sum(w[:-1]),
                        rank_limited=sum(z for z, (r, h) in zip(w, limits) if r < len(tr["mass"])),
                        order_limited=sum(z for z, (r, h) in zip(w, limits) if h < min(r, 8)),
                        robust=s["robust"]/tr["queries"], margin=s["margin"]/tr["queries"],
                        tail=s["tail"], shift=s["shift"], intercept_change=s["b"],
                        gap=s.get("gap", ""), loops=s.get("loops", ""), start=s.get("start", ""),
                        value=s.get("value", ""), lower=s.get("lower", ""),
                        attribution_error=tr["attribution_error"], compile_error=s["compile_error"],
                        merge_error=fit["error"][name]))
            else:
                result.append(dict(task=t, fold=j, half=side, method=m, n=tr["calibrate"], groups=tr["groups"],
                    effective=tr["effective"], width=doc["meta"][t][j]["width"],
                    options=1, active=int(tr["w"] > 1.e-9), total=tr["w"], full=tr["w"],
                    restricted=0., rank_limited=0., order_limited=0., robust="", margin="", tail="",
                    shift=tr["mu"]*(1.-tr["w"])+tr["b"], intercept_change=tr["b"],
                    gap=tr["gap"], loops=tr["loops"], start=tr["start"], value=tr["value"],
                    lower=tr["lower"], attribution_error="", compile_error="", merge_error=""))
    return result


def compare_games(r, p, original):
    kind = r["kind"]
    require(kind == ("exact" if p <= 10 else "sample"), "Wrong game")
    measures = display(r, p)
    if original:
        require(0 <= r["mae"] <= r["cross"], "Invalid cross check")
        if kind == "exact":
            require(r["cross"] < 1.e-8 and r["exact_display"] is None, "Enumeration mismatch")
            exact = measures
        else:
            require(r["exact_display"]["design"] == r["design"], "Exact reference drift")
            exact = display(r["exact_display"], p)
    else:
        require(r["exact_display"] is r["mae"] is r["cross"] is None, "Native oracle")
        exact = measures if kind == "exact" else dict.fromkeys(DISPLAY, "")
    return dict(**measures, **{"exact_"+k: v for k, v in exact.items()})


def fold_rows(doc, records):
    by_key, games, cost = {}, [], []
    for arm in ("native", "crest"):
        data = l.read(l.OUT/(arm+"_evaluations.jsonl"))
        require(list(data) == l.keys(doc, arm), "Evaluation coverage")
        for (t, j, m), row in data.items():
            r = row["results"]
            require(set(r) == (set(l.POLICIES) if arm == "crest" else {m, "plain_"+m}), "Policies")
            by_key.setdefault((t, j), {}).update(r)
            trial = records[t, j, m]
            halves = trial["fit"]["traces"]
            total = sum(v["kept"] for h in halves for v in h["paths"])
            cost.append(dict(task=t, fold=j, method=m, cpu=trial["cpu"]*1.e-9,
                             retained_both=total, deployed=trial["fit"].get("deployed", total)))
    for old in ("libraries", "sieve"):
        prior = l.read(l.OLD/(old+"_evaluations.jsonl"))
        for (t, j, m), row in prior.items():
            if m in PRIOR:
                by_key[t, j]["old_"+m] = dict(score=row["results"]["mean"], game=row["display"])
    folds = []
    for (t, j), values in sorted(by_key.items()):
        require(set(values) == set(METHODS), "Roster mismatch")
        p = doc["meta"][t][j]["width"]
        for m in METHODS:
            d = values[m]
            g = d["game"]
            require(g["design"] == values["crest"]["game"]["design"], "Different inputs for explanations")
            record = compare_games(g, p, m in (*l.POLICIES, "old_sieve", "old_solo"))
            folds.append(dict(task=t, fold=j, method=m, **scores(d["score"]), **record))
            games.append(dict(task=t, fold=j, method=m, kind=g["kind"], fields=p,
                              error=g["error"], mae=g["mae"], cross=g["cross"], **record))
    return folds, games, cost


def build():
    doc, records = checks.fits()
    folds, games, cost = fold_rows(doc, records)
    profiles = detail(doc, records)
    tasks = doc["meta"]
    panels = dict(all=list(tasks), arena=[t for t, d in tasks.items() if d[0]["panel"] == "arena"],
                  carte=[t for t, d in tasks.items() if d[0]["panel"] == "carte"],
                  small=[t for t, d in tasks.items() if d[0]["width"] <= 10],
                  wide=[t for t, d in tasks.items() if d[0]["width"] > 10],
                  no_whisky=[t for t in tasks if t != "whisky"],
                  reduced=[t for t in tasks if t not in ("whisky", "amazon")])
    by_task = aggregate(folds, ("task", "method"), MEASURES)
    exact = aggregate([r for r in folds if r["exact_mass90"] != ""], ("task", "method"), EXACT)
    lookup = {(r["task"], r["method"]): r for r in by_task}
    for r in exact:
        lookup[r["task"], r["method"]].update({k: r[k] for k in EXACT})
    for r in by_task:
        for k in EXACT:
            r.setdefault(k, "")
    stats, contrasts, mechanism = [], [], []
    for panel, source in panels.items():
        for m in METHODS:
            group = [lookup[t, m] for t in source]
            stats.append(dict(panel=panel, tasks=len(group), method=m,
                              **{k: mean(r[k] for r in group) if all(r[k] != "" for r in group) else ""
                                 for k in (*MEASURES, *EXACT)}))
        paired = {m: compare([lookup[t, "crest"]["loss"]-lookup[t, m]["loss"] for t in source])
                  for m in METHODS[1:]}
        adjusted = holm({m: paired[m]["p"] for m in l.LIBS}) if panel == "all" else {}
        for m, r in paired.items():
            contrasts.append(dict(panel=panel, rival=m, **r, holm3=adjusted.get(m, "")))
    for t in tasks:
        def delta(m, key="loss"):
            return lookup[t, "crest"][key]-lookup[t, m][key]
        current = [v for v in profiles if v["task"] == t and v["method"] == "crest"]
        mechanism.append(dict(task=t, panel=tasks[t][0]["panel"], crest=lookup[t, "crest"]["loss"],
                         **{"vs_"+m: delta(m) for m in METHODS[1:]},
                         **{k+"_vs_"+m: delta(m, "exact_"+k) for m in ("loss", "scale", "base")
                            for k in ("mass90", "fixed10", "free10", "relative")},
                         **{k: mean(v[k] for v in current) for k in
                            ("full", "restricted", "rank_limited", "order_limited", "robust", "tail")}))
    tail = effects.decomposition(profiles)
    transfer = effects.transfer(tail, mechanism)
    return {f"{name}.csv": to_csv(items) for name, items in dict(
        folds=folds, by_task=by_task, games=games, calibration=profiles, resources=cost,
        mechanism=mechanism, tail=tail, transfer=transfer, summary=stats, paired=contrasts).items()}


if __name__ == "__main__":
    for name, payload in build().items():
        l.save(l.OUT/name, payload)
        print(name, l.hash_file(l.OUT/name))
