"""Separate four-booster and five-method budgets. Prefix notation is one-based."""
from research.shared249.budget import times,lengths,frontier
from research.common250 import ledger as l
from research.common250.ledger import require


def schedule(rows):
    """Rows for a single task and split. Interaction Forests enters only the second cap."""
    schedules = [{m:times(rows[m],i) for m in l.CORE} for i in (None,0,1)]
    (cap,matched),(early,a),(late,b) = [lengths(c) for c in schedules]
    all_costs = {**schedules[0],l.IF:times(rows[l.IF])}
    cap5,five = lengths(all_costs)
    choices = {}
    for m,row in rows.items():
        count = dict(first=1)
        if m in l.CORE:
            count.update(cpu=matched[m],three=3,full=l.SLOTS,earlier=a[m],later=b[m])
        if m in l.ALL:
            count.update(five=five[m],three=3)
        idx = {s:l.incumbent(row,k) for s,k in count.items()}
        # Every prefix can be examined on the external test without selecting
        # a model by its test label. Repeated winners are fitted only once.
        winners = [l.incumbent(row,i+1) for i in range(len(row["paths"]))]
        choices[m] = dict(count=count,idx=idx,winners=winners)
    edges = {m:list(frontier(schedules[0],"common",m)) for m in l.LIBS}
    for m,rs in edges.items():
        require([(a,b) for a,b,n,d,closed,w in rs if not n and closed]==[
                (matched["common"],matched[m])],"Wrong zero-radius pair")
    extended = {m:list(frontier(all_costs,"common",m)) for m in l.ALL[1:]}
    for m,rs in extended.items():
        require([(a,b) for a,b,n,d,closed,w in rs if not n and closed]==[
                (five["common"],five[m])],"Wrong extended zero-radius pair")
    require(cap5>=cap and all(five[m]>=matched[m] for m in l.CORE),"Decreasing budget")
    return dict(cap=cap,cap5=cap5,earlier=early,later=late,choices=choices,edges=edges,extended=extended)
