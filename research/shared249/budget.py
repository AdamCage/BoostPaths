"""Exact affordability under multiplicative changes to the common CPU cutoff.

There is one unknown factor per method in a split, constant over its ordered
search. The cutoff is recomputed as the most expensive second prefix, so two
competitors cannot in general be perturbed independently at a fixed cutoff.
"""
from fractions import Fraction
from itertools import accumulate,product
from research.shared249 import ledger as l
from research.shared249.ledger import require


def times(row,pass_id=None):
    clocks = [list(accumulate(v["train"])) for v in row["clock"]]
    if pass_id is not None:
        return clocks[pass_id]
    return [max(pair) for pair in zip(*clocks,strict=True)]


def lengths(costs,floor=l.FLOOR):
    cap = max(c[floor-1] for c in costs.values())
    return cap,{m:sum(t<=cap for t in c) for m,c in costs.items()}


def radius(costs,wanted,floor=l.FLOOR):
    """Minimum common relative error to realize the requested prefix lengths.

    Unspecified methods only have to fit the floor. Return an exact infimum,
    whether it is attained and one funding method. None means impossible for
    every radius below one. Charges may be zero and prefixes may tie.
    """
    require(costs and set(wanted)<=set(costs) and all(1<=floor<=len(c)
            and 0<=c[0] and all(x<=y for x,y in zip(c,c[1:]))
            for c in costs.values()),"Bad CPU schedule")
    levels = {m:c[floor-1] for m,c in costs.items()}
    lower = max(levels.values())
    strict = []
    for m,k in wanted.items():
        c = costs[m]
        require(floor<=k<=len(c),"Bad prefix")
        lower = max(lower,c[k-1])
        if k<len(c):
            if c[k]==c[k-1]:
                return None
            strict.append(c[k])
    funders = [(t,m) for m,t in levels.items()
               if m not in wanted or costs[m][wanted[m]-1]==t]
    if not funders:
        return None
    limit,funder = max(funders)
    upper = min([limit,*strict])
    if not lower:
        return Fraction(0),True,funder
    if not upper:
        return None
    edge = Fraction(lower-upper,lower+upper)
    return edge,upper not in strict,funder


def attainable(item,epsilon):
    return item is not None and (item[0]<epsilon or (item[0]==epsilon and item[1]))


def frontier(costs,m,r,floor=l.FLOOR):
    """All joint prefixes for a contrast, including open radius endpoints."""
    for a,b in product(range(floor,len(costs[m])+1),range(floor,len(costs[r])+1)):
        edge = radius(costs,{m:a,r:b},floor)
        if edge is not None:
            v,closed,funder = edge
            yield [a,b,v.numerator,v.denominator,closed,funder]


def schedule(rows):
    """Rows for a single task and split. Only core methods affect the cap."""
    schedules = [{m:times(rows[m],i) for m in l.CORE} for i in (None,0,1)]
    (cap,matched),(early,a),(late,b) = [lengths(c) for c in schedules]
    choices = {}
    for m,row in rows.items():
        count = dict(first=1)
        if m in l.CORE:
            count.update(cpu=matched[m],three=3,full=l.SLOTS,earlier=a[m],later=b[m])
        idx = {s:l.incumbent(row,k) for s,k in count.items()}
        # Every prefix can be examined on the external test without selecting
        # a model by its test label. Repeated winners are fitted only once.
        winners = [l.incumbent(row,i+1) for i in range(len(row["paths"]))]
        choices[m] = dict(count=count,idx=idx,winners=winners)
    edges = {m:list(frontier(schedules[0],"shared",m)) for m in l.LIBS}
    for m,rs in edges.items():
        require([(a,b) for a,b,n,d,closed,w in rs if not n and closed]==[
                (matched["shared"],matched[m])],"Wrong zero-radius pair")
    return dict(cap=cap,earlier=early,later=late,choices=choices,edges=edges)
