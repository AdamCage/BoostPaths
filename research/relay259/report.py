"""Correct a duplicate output key in frozen tables.build, leaving all estimands fixed.

The original used "loose" both for a count and a log-loss delta. Verify the
single rename against the frozen code in verify.py.
"""
from research.relay259.tables import (
    c, summarize, aggregate, QUALITY, DISPLAY, MEASURES, METHODS, RULES, mean, compare, holm, to_csv,
)


def build():
    tasks, folds, games, gates = summarize()
    by_task = aggregate(folds, ("task", "method", "rule"), QUALITY)
    attr = aggregate(games, ("task", "method"), DISPLAY)
    d = {(r["task"], r["method"]): r for r in attr}
    for r in by_task:
        if r["rule"] == "mean":
            r.update({k: d[r["task"], r["method"]][k] for k in DISPLAY})
        else:
            r.update(dict.fromkeys(DISPLAY, ""))
    lookup = {(r["task"], r["method"], r["rule"]): r for r in by_task}
    panels = dict(all=list(tasks), arena=[t for t in tasks if tasks[t] == "arena"],
                  carte=[t for t in tasks if tasks[t] == "carte"],
                  exact=sorted({r["task"] for r in games if r["kind"] == "exact"}),
                  reduced=[t for t in tasks if t not in ("amazon", "whisky")])
    summary, contrasts = [], []
    for panel, source in panels.items():
        for rule in RULES:
            for m in METHODS:
                group = [lookup[t, m, rule] for t in source]
                summary.append(dict(panel=panel, tasks=len(group), method=m, rule=rule,
                                    **{k: mean(r[k] for r in group) if group[0][k] != "" else ""
                                       for k in MEASURES}))
            stats = {m: compare([lookup[t, "sieve", rule]["loss"]-lookup[t, m, rule]["loss"]
                                 for t in source]) for m in METHODS[1:]}
            adjusted = (holm({m: stats[m]["p"] for m in c.LIBS})
                        if panel == "all" and rule == "mean" else {})
            for m, result in stats.items():
                contrasts.append(dict(panel=panel, rule=rule, rival=m, **result,
                                      holm3=adjusted.get(m, "")))
    mechanisms = []
    for t in tasks:
        current = [r for r in gates if r["task"] == t and r["method"] == "sieve"]
        other = [r for r in gates if r["task"] == t and r["method"] == "loose"]
        final = [r for r in current if r["deployed"]]
        mechanisms.append(dict(task=t, pairs=sum(r["pairs"] for r in final),
                               calibrated=sum(r["active"] > 0 for r in current),
                               deployed=sum(r["active"] > 0 for r in final),
                               direct=sum(r["direct"] for r in final), support=sum(r["support"] for r in final),
                               loose_deployed=sum(r["active"] > 0 for r in other if r["deployed"]),
                               **{m: lookup[t, "sieve", "mean"]["loss"]-lookup[t, m, "mean"]["loss"]
                                  for m in METHODS[1:]}))
    return {f"{name}.csv": to_csv(rows) for name, rows in dict(
        folds=folds, by_task=by_task, games=games, gates=gates, mechanism=mechanisms,
        summary=summary, paired=contrasts).items()}


if __name__ == "__main__":
    for name, blob in build().items():
        c.save(c.OUT/name, blob)
        print(name, c.hash_file(c.OUT/name))
