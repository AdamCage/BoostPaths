"""Rebuild source, split, time, selection and explanation tables from the locked logs."""
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from statistics import mean
from math import log,sqrt
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.guarded247.tables import holm,comparison,render,fields,EPS
from research.corner251 import records,ledger as l,budget


@lru_cache(maxsize=1)
def inputs():
    return records.verify()


PRIMARY = ("first","vote","direct")
INTEGRATED = ("vote","threevote","fullvote")


def paired(values,rep,tasks):
    out = []
    def rivals(rules):
        return [("corner",a,m,b) for a,b in rules for m in l.LIBS]
    for family,batch in (
            ("first",rivals([("first","first")])),
            ("vote",rivals([("vote","vote")])),
            ("direct",rivals([("vote","best")])),
            ("standard",rivals([("best","best")])),
            ("equal",rivals([(a,a) for a in ("three","full","threevote","fullvote")])),
            ("geometry",[("corner","first",m,"first") for m in ("shared","common")]),
            ("sampling",[("corner","fourth",m,"first") for m in ("dry","legacy")]),
            ("selection",[(m,"vote",m,a) for m in l.CORE for a in ("matched","mean","boot")])):
        group = []
        for name,a,m,b in batch:
            left,right = values[name,a],values[m,b]
            d = [x-y for x,y in zip(left,right,strict=True)]
            pairs = [(mean(z for k,z in enumerate(d) if k!=i and k!=j),i,j)
                     for i,j in combinations(range(len(d)),2)]
            lo,hi = min(pairs),max(pairs)
            group.append(dict(rep=rep,method=name,rule=a,rival=m,right=b,**comparison(family,left,right),
                              low2=lo[0],high2=hi[0],remove1=tasks[hi[1]],remove2=tasks[hi[2]],holm9=None))
        if rep=="all":
            for j,a in holm({i:v["p"] for i,v in enumerate(group)}).items():
                group[j]["holm"] = a
        out.extend(group)
    if rep=="all":
        for j,a in holm({i:v["p"] for i,v in enumerate(out) if v["group"] in PRIMARY}).items():
            out[j]["holm9"] = a
    return out


def measurement(item,fields):
    score = item["score"]
    game = item["display"]
    return dict(**{k:score[k] for k in ("loss","auc","brier")},
                frac=game["size"]/(32*fields),error=game["error"],
                **{f:game[f]/(96 if f in ("reserve","signed") else 32)
                   for f in ("active","reserve","signed","fixed05","fixed10","free05","free10")})


def interactive():
    doc,rows,fits = inputs()
    panel = tables()["panel"]
    index = {(r["task"],r["split"],r["model"],r["rule"]):r for r in panel}
    def item(t,j,m):
        keys = ("loss","auc","brier","cpu","trees","frac","fixed10","free10","slot")
        pools = {a:{k:index[t,j,m,a][k] for k in keys} for a in l.policies(m)}
        for a,pool in pools.items():
            pool["weights"] = fits[t,j,m]["results"][a]["weights"]
        return dict(best=rows[t,j,m]["best"],pools=pools)
    return {t:dict(n=[s["n"] for s in g],width=g[0]["width"],fields=fields(g[0]),
                   models={m:[item(t,j,m) for j in l.REPS] for m in l.MODES})
            for t,g in doc["meta"].items()}


METRICS = ("loss","auc","brier","trees","cpu_a","cpu_b","cpu","pred","explain","frac",
           "active","reserve","signed","fixed05","fixed10","free05","free10","afford","slot","support","mass")
COUNTS = ("nodes","pairs","xor","continued","parents","level_count","offers","multiple",
          "best","selected","gain")


def aggregate(rows,keys):
    for k in keys:
        l.require(all((r[k] is None)==(rows[0][k] is None) for r in rows),"Missing value pattern")
    return {k:mean(r[k] for r in rows) if rows[0][k] is not None else None for k in keys}


def diagnostics(key,v,e,n):
    results = e["results"]
    w = results["vote"]["weights"]
    info = v["votes"][len(w)-1]
    hard = results["matched"]["score"]["loss"]
    mixed = results["vote"]["score"]["loss"]
    weighted = sum(x*r["score"]["loss"] for x,r in zip(w,e["entries"]))
    ref = results["boot"]["weights"]
    count = sum(x>0. for x in w)
    return dict(**key,prefix=len(w),support=count,multiple=int(count>1),mass=max(w),
                effective=1/sum(x*x for x in w),tv=sum(abs(a-b) for a,b in zip(w,ref,strict=True))/2,
                switches=info["switches"],rate=info["switches"]/n,regret=info["regret"],
                bound=info["bound"],val_gain=min(info["losses"])+info["regret"]-info["validation"],
                shift=weighted-hard,gain=weighted-mixed,delta=mixed-hard,
                **{f:e["law"][f]/32 for f in ("nominal","half","all")})


def error_radius(jobs,slots,draws,alpha=.05):
    # Union of all nontrivial subsets, even at prefixes not ultimately chosen.
    # This controls finite bootstrap error only, under iid draws within a job.
    comparisons = jobs*sum(2**k-2 for k in range(2,slots+1))
    return sqrt(log(comparisons/alpha)/(2*draws))


def cost(v,a,k,i):
    if a=="fourth":
        return v["clock"][i]["train"][3]
    return budget.times(v,a in INTEGRATED,i)[k-1]+(v["clock"][i]["boot"] if a=="boot" else 0)


@lru_cache(maxsize=1)
def tables():
    doc,rows,fits = inputs()
    jobs = json.loads(l.LOCK.read_bytes())["jobs"]
    panel,trials,trees,design,limits,clocks = [],[],[],[],[],[]
    integration,costs = [],[]
    tasks = list(doc["meta"])
    for t,parts in doc["meta"].items():
        for j,s in enumerate(parts):
            design.append(dict(task=t,split=j,columns=s["width"],fields=fields(s),
                               **dict(zip(("train","valid","test"),s["n"])),
                               **dict(zip(("train_y","valid_y","test_y"),s["positive"]))))
    for k,v in rows.items():
        t,j,m = k
        e = fits[k]
        plan = jobs[t][j]
        choices = plan["choices"][m]
        key = dict(task=t,split=j,model=m)
        clock = e["clock"][0]
        for i,z in enumerate(v["paths"]):
            item = e["entries"][i]
            trials.append(dict(**key,slot=i+1,cpu_a=v["clock"][0]["train"][i]/1.e9,
                               cpu_b=v["clock"][1]["train"][i]/1.e9,
                               cumulative=budget.times(v)[i]/1.e9,integrated=budget.times(v,True)[i]/1.e9,
                               tried=len(z["curve"]),at_cap=int(len(z["curve"])==l.CAP),
                               winner=l.incumbent(v,i+1)+1,test_loss=item["score"]["loss"],
                               **{f:z[f] for f in ("rounds","kept","best","checked")}))
            if m not in l.LIBS:
                trees.append(dict(**key,slot=i+1,**{f:item["structure"][f] for f in COUNTS}))
        if m in l.CORE:
            integration.append(diagnostics(key,v,e,doc["meta"][t][j]["n"][1]))
            for label,details in e["timing"].items():
                for a,loss in details.items():
                    clocks.append(dict(**key,clock=label,rule=a,loss=loss,
                                       prefix=len(plan[label]["choices"][m][a]),cap=plan[label]["cap"]/1.e9))
        if m=="corner":
            c,b = [max(u["train"][0] for u in rows[t,j,q]["clock"]) for q in (m,"old")]
            costs.append(dict(task=t,split=j,corner=c/1.e9,old=b/1.e9,faster=int(c<b),tie=int(c==b)))
        for a in l.policies(m):
            w = choices[a]
            n = len(w)
            i = w.index(max(w))
            support = [q for q,x in enumerate(w) if x>0.]
            metrics = measurement(e["results"][a],fields(doc["meta"][t][j]))
            x,y = (cost(v,a,n,r) for r in (0,1))
            price = max(x,y)
            if a in ("vote","best"):
                cap = plan["cap"]
                l.require(price<=cap and (n==l.slots(m) or budget.times(v,a=="vote")[n]>cap),"Prefix cost")
                limits.append(dict(**key,rule=a,cap=cap/1.e9,spent=price/1.e9,left=(cap-price)/1.e9,
                                   afford=n,slot=i+1,full=int(n==l.slots(m)),
                                   change=int(plan["earlier"]["choices"][m][a]!=plan["later"]["choices"][m][a]),
                                   leader=int(budget.times(v,True)[l.FLOOR-1]==cap)))
            panel.append(dict(**key,rule=a,afford=1 if a=="fourth" else n,slot=i+1,**metrics,
                              support=len(support),mass=max(w),trees=sum(v["paths"][q]["kept"] for q in support),
                              cpu_a=x/1.e9,cpu_b=y/1.e9,cpu=price/1.e9,
                              pred=sum(clock["predict"][q] for q in support)/1.e9,
                              explain=sum(clock["explain"][q] for q in support)/1.e9))
    radius = error_radius(len(integration),l.SLOTS,l.DRAWS)
    for r in integration:
        r.update(mc_radius=radius,tv_min=max(0.,r["tv"]-radius),tv_max=min(1.,r["tv"]+radius))
    sources,summary,tests,counts = [],[],[],[]
    for m in l.MODES:
        if m not in l.LIBS:
            g = [r for r in trees if r["model"]==m and r["slot"]==1]
            counts.append(dict(model=m,**{f:sum(s[f] for s in g) if g[0][f] is not None else None
                                         for f in COUNTS}))
    for rep in ("all",*l.REPS):
        values = {}
        for m in l.MODES:
            for a in l.policies(m):
                group = [r for r in panel if r["model"]==m and r["rule"]==a and
                         (rep=="all" or r["split"]==rep)]
                by_task = [dict(task=t,model=m,rule=a,
                                **aggregate([r for r in group if r["task"]==t],METRICS))
                           for t in doc["meta"]]
                if rep=="all":
                    sources.extend(by_task)
                values[m,a] = [r["loss"] for r in by_task]
                summary.append(dict(rep=rep,model=m,rule=a,**aggregate(by_task,METRICS),
                                    max_error=max(r["error"] for r in group)))
        tests.extend(paired(values,rep,tasks))
    return dict(design=design,trials=trials,panel=panel,sources=sources,summary=summary,
                paired=tests,topology=trees,counts=counts,limits=limits,clocks=clocks,
                integration=integration,costs=costs)


def verify(build=False):
    for i,(name,rs) in enumerate(tables().items(),1):
        p = l.OUT/(name+".csv")
        data = render(rs)
        if build:
            l.save(p,data)
        l.require(p.read_bytes()==data,"Unexpected "+name+" summary")
    return i


if __name__=="__main__":
    l.require(sys.argv[1:] in ([],["--build"]),"Unknown arguments")
    print("Verified",verify(bool(sys.argv[1:])),"tables")
