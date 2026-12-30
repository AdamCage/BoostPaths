"""Rebuild source, split, time, selection and explanation tables from the locked logs."""
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from statistics import mean
import csv
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.guarded247.tables import holm,comparison,render,fields,EPS
from research.gate252 import records,ledger as l,budget,transfer


@lru_cache(maxsize=1)
def inputs():
    return records.verify()


PRIMARY = ("first","mean","direct","avgfull")


def paired(values,rep,tasks):
    out = []
    def rivals(rules):
        return [("cycle",a,m,b) for a,b in rules for m in l.LIBS]
    for family,batch in (
            ("first",rivals([("first","first")])),
            ("mean",rivals([("mean","mean")])),
            ("direct",rivals([("mean","best")])),
            ("avgfull",rivals([("avgfull","avgfull")])),
            ("standard",rivals([("best","best")])),
            ("equal",rivals([(a,a) for a in ("three","full","avgthree")])),
            ("ablation",[("cycle","first",m,"first") for m in l.MODES if m not in l.CORE]),
            ("selection",[(m,"mean",m,"best") for m in l.CORE])):
        group = []
        for name,a,m,b in batch:
            left,right = values[name,a],values[m,b]
            d = [x-y for x,y in zip(left,right,strict=True)]
            pairs = [(mean(z for k,z in enumerate(d) if k!=i and k!=j),i,j)
                     for i,j in combinations(range(len(d)),2)]
            lo,hi = min(pairs),max(pairs)
            group.append(dict(rep=rep,method=name,rule=a,rival=m,right=b,**comparison(family,left,right),
                              low2=lo[0],high2=hi[0],remove1=tasks[hi[1]],remove2=tasks[hi[2]],holm12=None))
        if rep=="all":
            for j,a in holm({i:v["p"] for i,v in enumerate(group)}).items():
                group[j]["holm"] = a
        out.extend(group)
    if rep=="all":
        for j,a in holm({i:v["p"] for i,v in enumerate(out) if v["group"] in PRIMARY}).items():
            out[j]["holm12"] = a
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
    return {t:dict(n=[s["n"] for s in g],width=g[0]["width"],widths=[s["width"] for s in g],fields=fields(g[0]),
                   models={m:[item(t,j,m) for j in l.REPS] for m in l.MODES})
            for t,g in doc["meta"].items()}


METRICS = ("loss","auc","brier","trees","cpu_a","cpu_b","cpu","pred","explain","frac",
           "active","reserve","signed","fixed05","fixed10","free05","free10","afford","slot","support","mass")
COUNTS = ("nodes","pairs","xor","continued","parents","level_count","offers","multiple",
          "best","selected","gain","proposed","rejected","budget","spent","candidates","changed",
          "nominal","worst","realized","protected","clips")


def aggregate(rows,keys):
    for k in keys:
        l.require(all((r[k] is None)==(rows[0][k] is None) for r in rows),"Missing value pattern")
    return {k:mean(r[k] for r in rows) if rows[0][k] is not None else None for k in keys}


@lru_cache(maxsize=1)
def tables():
    doc,rows,fits = inputs()
    jobs = json.loads(l.LOCK.read_bytes())["jobs"]
    panel,trials,trees,design,limits,clocks = [],[],[],[],[],[]
    games = []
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
                               cumulative=budget.times(v)[i]/1.e9,
                               tried=len(z["curve"]),at_cap=int(len(z["curve"])==l.CAP),
                               winner=l.incumbent(v,i+1)+1,test_loss=item["score"]["loss"],
                               **{f:z[f] for f in ("rounds","kept","best","checked")}))
            if m not in l.LIBS:
                trees.append(dict(**key,slot=i+1,**{f:item["structure"][f] for f in COUNTS}))
        if m in l.CORE:
            if m=="cycle":
                games.extend(dict(task=t,split=j,**r) for r in e["entries"][0]["games"])
            for label,details in e["timing"].items():
                for a,loss in details.items():
                    clocks.append(dict(**key,clock=label,rule=a,loss=loss,
                                       prefix=len(plan[label]["choices"][m][a]),cap=plan[label]["cap"]/1.e9))
        for a in l.policies(m):
            w = choices[a]
            n = len(w)
            i = w.index(max(w))
            support = [q for q,x in enumerate(w) if x>0.]
            metrics = measurement(e["results"][a],fields(doc["meta"][t][j]))
            x,y = (budget.times(v,r)[n-1] for r in (0,1))
            price = max(x,y)
            if a in ("mean","best"):
                cap = plan["cap"]
                l.require(price<=cap and (n==l.slots(m) or budget.times(v)[n]>cap),"Prefix cost")
                limits.append(dict(**key,rule=a,cap=cap/1.e9,spent=price/1.e9,left=(cap-price)/1.e9,
                                   afford=n,slot=i+1,full=int(n==l.slots(m)),
                                   change=int(plan["earlier"]["choices"][m][a]!=plan["later"]["choices"][m][a]),
                                   leader=int(budget.times(v)[l.FLOOR-1]==cap)))
            panel.append(dict(**key,rule=a,afford=n,slot=i+1,**metrics,
                              support=len(support),mass=max(w),trees=sum(v["paths"][q]["kept"] for q in support),
                              cpu_a=x/1.e9,cpu_b=y/1.e9,cpu=price/1.e9,
                              pred=sum(clock["predict"][q] for q in support)/1.e9,
                              explain=sum(clock["explain"][q] for q in support)/1.e9))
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
    past,legacy = development()
    return dict(design=design,trials=trials,panel=panel,sources=sources,summary=summary,
                paired=tests,topology=trees,counts=counts,limits=limits,clocks=clocks,
                games=games,past=past,legacy=legacy)


def development():
    saved = transfer.verify()
    with (l.OUT/"history.csv").open("r",encoding="utf-8",newline="") as stream:
        old = list(csv.DictReader(stream))
    extended,tests = [],[]
    for item in old:
        s,t = int(item["series"]),item["task"]
        rows = [saved[s,t,j]["cycle"] for j in l.REPS]
        p = int(item["fields"])
        stats = aggregate([measurement(r,p) for r in rows],("loss","frac","fixed10","free10"))
        rec = dict(series=s,task=t,cycle=stats.pop("loss"),**stats,
                   offers=sum(r["offers"] for r in rows),used=sum(r["used"] for r in rows))
        extended.append(dict(**rec,**{m:float(item[m]) for m in ("shared","common",*l.LIBS)}))
    for group in ("all",249,250,251):
        for m in ("shared","common",*l.LIBS):
            sub = [(q,t) for q,t in zip(extended,old,strict=True) if group in ("all",q["series"])]
            left = [q["cycle"] for q,t in sub]
            right = [float(t[m]) for q,t in sub]
            diff = {f:mean(q[f]-float(t[m+"_"+f]) for q,t in sub) for f in ("frac","fixed10","free10")}
            tests.append(dict(series=group,rival=m,loss=mean(left),control=mean(right),
                              **diff,**comparison("development",left,right)))
    return extended,tests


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
