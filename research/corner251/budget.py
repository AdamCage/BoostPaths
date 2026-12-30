"""Same CPU limit for a sequential prefix with and without integration."""
from itertools import accumulate
from research.corner251 import ledger as l


def times(row,vote=False,rep=None):
    clocks = []
    for c in row["clock"]:
        costs = [v+(w if vote else 0) for v,w in zip(c["train"],c["vote"],strict=True)]
        clocks.append(list(accumulate(costs)))
    return clocks[rep] if rep is not None else [max(v) for v in zip(*clocks,strict=True)]


def schedule(rows,rep=None):
    cap = max(times(rows[m],True,rep)[l.FLOOR-1] for m in l.CORE)
    out = {}
    for m in l.MODES:
        row = rows[m]
        hard = sum(v<=cap for v in times(row,False,rep))
        soft = sum(v<=cap for v in times(row,True,rep))
        choices = {"first":[1.]}
        if m in l.CORE:
            l.require(l.FLOOR<=soft<=hard<=l.SLOTS,"Clock nesting")
            def best(k):
                i = l.incumbent(row,k)
                return [float(j==i) for j in range(k)]
            def vote(k):
                return row["votes"][k-1]["weights"]
            choices.update(best=best(hard),vote=vote(soft),matched=best(soft),mean=[1./soft]*soft,
                           three=best(3),full=best(l.SLOTS),threevote=vote(3),fullvote=vote(l.SLOTS),
                           fourth=[0.,0.,0.,1.],boot=[x/l.DRAWS for x in row["boot"][soft-1]],
                           avgfull=[1./l.SLOTS]*l.SLOTS)
        l.require(set(choices)==set(l.policies(m)),"Policy coverage")
        out[m] = choices
    return dict(cap=cap,choices=out)


def plans(rows):
    main = schedule(rows)
    for rep,key in enumerate(("earlier","later")):
        main[key] = schedule(rows,rep)
    return main
