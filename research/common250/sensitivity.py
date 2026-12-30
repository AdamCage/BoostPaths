"""Sharp marginal ranges and infima across timing errors. Standard library only."""
from fractions import Fraction as F
from collections import defaultdict
from research.common250 import ledger as l


def aggregate(events,sources):
    """Sweep exact edge events, including the side of each endpoint.

    Loss differences are computed on the exact rationals of the archived
    binary64 losses. Bounds for different contrasts need not hold together.
    """
    high,low = {},{}
    n = len(sources)
    change = {"negative":None,"majority":None}
    profile,individual = [],[]
    probes = {F(0),F(1,20),F(1,10),F(1,4)}
    for e in probes:
        events.setdefault((e,False),[])
    for (edge,open_edge),batch in sorted(events.items()):
        for key,d in batch:
            high[key] = max(high.get(key,d),d)
            low[key] = min(low.get(key,d),d)
        a,b = {},{}
        for t in sources:
            a[t],b[t] = [sum(z[t,j] for j in l.REPS)/len(l.REPS) for z in (low,high)]
        lo,hi = sum(a.values())/n,sum(b.values())/n
        best,worst = [sum(v < -F(1,10**12) for v in x.values()) for x in (a,b)]
        if not profile:
            l.require(lo==hi and not open_edge and not edge,"Missing nominal schedule")
            baseline = dict(negative=lo<0,majority=best*2>n)
        for k,v in (("negative",(lo<0,hi<0)),("majority",(best*2>n,worst*2>n))):
            if change[k] is None and any(y!=baseline[k] for y in v):
                change[k] = (edge,not open_edge)
        item = dict(radius=float(edge),num=edge.numerator,den=edge.denominator,inclusive=int(not open_edge),
                    lo=float(lo),hi=float(hi),min_wins=worst,max_wins=best)
        if not open_edge and edge in probes:
            for t in sources:
                individual.append(dict(task=t,radius=float(edge),lo=float(a[t]),hi=float(b[t])))
        if (not open_edge and edge in probes) or any(
                item[k]!=profile[-1][k] for k in ("lo","hi","min_wins","max_wins")):
            profile.append(item)
    breaks = []
    for k,v in change.items():
        breaks.append(dict(test=k,start=int(baseline[k]),radius=None if v is None else float(v[0]),
                           num=None if v is None else v[0].numerator,den=None if v is None else v[0].denominator,
                           inclusive=None if v is None else int(v[1])))
    return profile,individual,breaks


def sweep(jobs,index,rule):
    require_key = "edges" if rule=="cpu" else "extended"
    frontiers,profiles,individual,thresholds = [],[],[],[]
    for m in (l.LIBS if rule=='cpu' else l.ALL[1:]):
        events = defaultdict(list)
        for t,parts in jobs.items():
            for j,entry in enumerate(parts):
                def chosen(model,count):
                    i = entry["choices"][model]["winners"][count-1]
                    return i,F(index[t,j,model,i]["score"]["loss"])
                for a,b,n,d,closed,funder in entry[require_key][m]:
                    x,u = chosen("common",a)
                    y,v = chosen(m,b)
                    events[F(n,d),not closed].append(((t,j),u-v))
                    frontiers.append(dict(rule=rule,task=t,split=j,rival=m,left=a,right=b,ours=x+1,theirs=y+1,
                                          num=n,den=d,inclusive=int(closed),funder=funder,delta=float(u-v)))
        for out,rows in zip((profiles,individual,thresholds),aggregate(events,jobs),strict=True):
            out.extend(dict(rule=rule,rival=m,**v) for v in rows)
    return dict(frontiers=frontiers,profiles=profiles,ranges=individual,thresholds=thresholds)
