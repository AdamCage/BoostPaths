"""Recompute the non-overlapping development and confirmation summaries."""
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from statistics import mean,median
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.guarded247 import tables as dev
from research.guarded247.tables import holm,comparison,render,fields,EPS,aggregate
from research.pooled248 import pilot,regularize,records,ledger as l


@lru_cache(maxsize=1)
def inputs():
    return records.verify()


def development():
    ref = {(r["task"],r["model"]):r["loss"] for r in dev.tables()["sources"] if r["rule"]=="first"}
    tasks = sorted(set(k for k,m in ref))
    for stage,file,grid in ((1,l.OUT/"pilot.jsonl",pilot.GRID),(2,regularize.FILE,regularize.GRID)):
        rows = pilot.verify(file,grid)
        for k in grid:
            group = [r for (t,j,m),r in rows.items() if m==k]
            loss = {t:mean(rows[t,j,k]["loss"] for j in l.REPS) for t in tasks}
            wins = {m:sum(loss[t]<ref[t,m]-EPS for t in tasks) for m in l.LIBS}
            yield dict(stage=stage,variant=k,**aggregate(group,("loss","auc","brier")),
                       **wins,total=sum(wins.values()),trees=mean(r["rounds"] for r in group),
                       cpu=mean(r["cpu"] for r in group)/1.e9,
                       nodes=sum(r["structure"]["nodes"] for r in group),
                       shared=sum(r["shared"] for r in group),pairs=sum(r["structure"]["pairs"] for r in group))


def paired(values,rep):
    out = []
    def add(family,a,m,b):
        left,right = values["joint",a],values[m,b]
        row = dict(rep=rep,left=a,rival=m,right=b,**comparison(family,left,right))
        out.append(row)
        return row
    for family,batch in (
            ("primary",[("first",m,"first") for m in l.LIBS]),
            ("secondary",[(a,m,a) for a in l.RULES[1:] for m in l.LIBS]),
            ("ablation",[("first",m,"first") for m in l.MODES if m not in l.CORE]),
            ("challenge",[("first",m,"best") for m in l.LIBS])):
        group = [add(family,*k) for k in batch]
        if rep=="all" and family!="challenge":
            for j,a in holm({i:v["p"] for i,v in enumerate(group)}).items():
                group[j]["holm"] = a
    return out


def entry(v,r,a,p):
    c,d = v["clock"][0],r["clock"][0]
    game = r["display"][a]
    score = r["scores"][a]
    spent = (0,) if a=="first" else (1,) if a=="standard" else (0,1,2)
    kept = (v["best"],) if a=="best" else spent
    x,y = (sum(clock["train"][i] for i in spent)/1.e9 for clock in (c,d))
    return dict(**{k:score[k] for k in ("loss","auc","brier")},
                cpu=max(x,y),cpu_a=x,cpu_b=y,trees=sum(v["paths"][i]["kept"] for i in kept),
                pred=sum(d["predict"][i] for i in kept)/1.e9,
                explain=sum(d["explain"][i] for i in kept)/1.e9,
                frac=game["size"]/(32*p),error=game["error"],
                **{f:game[f]/(96 if f in ("reserve","signed") else 32)
                   for f in ("active","reserve","signed","fixed05","fixed10","free05","free10")})


def interactive():
    doc,rows,fits = inputs()
    def item(k,p):
        v,r = rows[k],fits[k]
        keys = ("loss","auc","brier","cpu","trees","frac","fixed10","free10")
        pools = {}
        for a in l.policies(k[2]):
            point = entry(v,r,a,p)
            pools[a] = {name:point[name] for name in keys}
        return dict(best=v["best"],pools=pools)
    return {t:dict(n=[s["n"] for s in g],width=g[0]["width"],fields=fields(g[0]),
                   models={m:[item((t,j,m),fields(s)) for j,s in enumerate(g)] for m in l.MODES})
            for t,g in doc["meta"].items()}


METRICS = ("loss","auc","brier","trees","cpu_a","cpu_b","cpu","pred","explain","frac",
           "active","reserve","signed","fixed05","fixed10","free05","free10")
COUNTS = ("nodes","pairs","xor","continued","shared","parents","multiple","level_count",
          "covered","calls","excess","base","gain","bound")


def exploratory(sources):
    """Post hoc influence analysis, separate from the registered families."""
    tasks = sorted({r["task"] for r in sources})
    v = {(r["task"],r["model"]):r for r in sources if r["rule"]=="first"}
    for m in l.MODES:
        if m in l.LIBS:
            continue
        for b in l.LIBS:
            left,right = [v[t,m]["loss"] for t in tasks],[v[t,b]["loss"] for t in tasks]
            diff = [x-y for x,y in zip(left,right)]
            influence = [(mean(z for k,z in enumerate(diff) if k!=i and k!=j),tasks[i],tasks[j])
                         for i,j in combinations(range(len(tasks)),2)]
            lo,hi = min(influence),max(influence)
            gap = lambda f:mean(v[t,m][f]-v[t,b][f] for t in tasks)
            yield dict(model=m,rival=b,**comparison("exploratory",left,right),
                       low2=lo[0],high2=hi[0],delete_a=hi[1],delete_b=hi[2],
                       size_delta=gap("frac"),stable_delta=gap("fixed10"),
                       auc_delta=gap("auc"),brier_delta=gap("brier"))


def menu_rows(t,j,p,frontiers,lines):
    if p is None:
        return
    used = [q["count"] for q in p["probes"]]
    detail = dict(task=t,split=j,depth=p["depth"],parents=len(p["parents"]),thresholds=p["thresholds"])
    changes = sum(a["cut"]!=b["cut"] for a,b in zip(p["path"],p["path"][1:]))
    swaps = sum(not set(b["exceptions"])<=set(a["exceptions"])
                for a,b in zip(p["path"],p["path"][1:]))
    frontiers.append(dict(**detail,segments=len(p["path"]),changes=changes,swaps=swaps,
                          zero=used[0],half=used[1],nominal=used[2],double=used[3],
                          members=len(p["probes"][2]["members"]),price=p["price"],
                          error=p["error"],reconstruction=p["reconstruction"]))
    for z in p["path"]:
        col,cut = divmod(z["cut"],p["bins"]) if z["cut"]>=0 else (-1,-1)
        lines.append(dict(**detail,price=z["start"],exceptions=z["count"],
                          members=len(z["members"]),threshold=cut,column=col,
                          intercept=z["amount"],beta=z["beta"]))


@lru_cache(maxsize=1)
def tables():
    doc,rows,fits = inputs()
    panel,trials,trees,design,frontiers,lines = [],[],[],[],[],[]
    for t,parts in doc["meta"].items():
        l.require(len({r["groups"][2] for r in parts})==1,"External role changed")
        for j,s in enumerate(parts):
            design.append(dict(task=t,split=j,columns=s["width"],fields=fields(s),
                               **dict(zip(("train","valid","test"),s["n"])),
                               **dict(zip(("train_y","valid_y","test_y"),s["positive"]))))
    for k,v in rows.items():
        t,j,m = k
        e = fits[k]
        c,d = v["clock"][0],e["clock"][0]
        key = dict(task=t,split=j,model=m)
        if m=="joint":
            menu_rows(t,j,e["frontier"],frontiers,lines)
        for i,z in enumerate(v["paths"]):
            trials.append(dict(**key,slot=i+1,cpu_a=c["train"][i]/1.e9,cpu_b=d["train"][i]/1.e9,
                               tried=len(z["curve"]),at_cap=int(len(z["curve"])==l.CAP),
                               **{f:z[f] for f in ("rounds","kept","best","checked")}))
            if m not in l.LIBS:
                trees.append(dict(**key,slot=i+1,**{f:e["structure"][i].get(f) for f in COUNTS}))
        for a in l.policies(m):
            panel.append(dict(**key,rule=a,winner=v["best"]+1,
                              **entry(v,e,a,fields(doc["meta"][t][j]))))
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
        tests.extend(paired(values,rep))
    return dict(development=list(development()),design=design,trials=trials,panel=panel,
                sources=sources,summary=summary,paired=tests,topology=trees,counts=counts,
                frontiers=frontiers,segments=lines,influence=list(exploratory(sources)))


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
