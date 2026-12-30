"""Charge the maximum of the two cumulative CPU times at a common ceiling."""
from itertools import accumulate
from research.gate252 import ledger as l


def times(row,rep=None):
    clocks = [list(accumulate(v["train"])) for v in row["clock"]]
    return clocks[rep] if rep is not None else [max(v) for v in zip(*clocks,strict=True)]


def schedule(rows,rep=None):
    cap = max(times(rows[m],rep)[l.FLOOR-1] for m in l.CORE)
    out = {}
    for m in l.MODES:
        row = rows[m]
        n = sum(v<=cap for v in times(row,rep))
        choices = {"first":[1.]}
        if m in l.CORE:
            l.require(l.FLOOR<=n<=l.SLOTS,"Clock nesting")
            def best(k):
                i = l.incumbent(row,k)
                return [float(j==i) for j in range(k)]
            def mean(k):
                return [1./k]*k
            choices.update(best=best(n),mean=mean(n),three=best(3),
                           full=best(l.SLOTS),avgthree=mean(3),avgfull=mean(l.SLOTS))
        l.require(set(choices)==set(l.policies(m)),"Policy coverage")
        out[m] = choices
    return dict(cap=cap,choices=out)


def plans(rows):
    main = schedule(rows)
    for rep,key in enumerate(("earlier","later")):
        main[key] = schedule(rows,rep)
    return main
