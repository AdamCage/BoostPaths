"""Source-level measurements, controls and sharp timing sensitivity from locked runs."""
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from statistics import mean
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.guarded247.tables import holm,comparison,render,fields,EPS
from fractions import Fraction
from research.common250 import records,ledger as l,budget,sensitivity


@lru_cache(maxsize=1)
def inputs():
    return records.verify()


def paired(values,rep,tasks):
    out = []
    for family,batch in (
            ("first",[("first",m) for m in l.LIBS]),
            ("cpu",[("cpu",m) for m in l.LIBS]),
            ("equal",[(a,m) for a in ("three","full") for m in l.LIBS]),
            ("ablation",[("first",m) for m in l.MODES if m not in l.ALL]),
            ("expanded",[("five",m) for m in l.ALL[1:]]),
            ("iforest",[(a,l.IF) for a in ("first","three")]),
            ("template",[("first",m) for m in l.ALL[1:]]),
            ("clock",[(a,m) for a in ("earlier","later") for m in l.LIBS])):
        group = []
        for a,m in batch:
            name = "template" if family=="template" else "common"
            left,right = values[name,a],values[m,a]
            d = [x-y for x,y in zip(left,right)]
            pairs = [(mean(z for k,z in enumerate(d) if k!=i and k!=j),i,j)
                     for i,j in combinations(range(len(d)),2)]
            lo,hi = min(pairs),max(pairs)
            group.append(dict(rep=rep,method=name,rule=a,rival=m,**comparison(family,left,right),
                              no_pir=mean(v for k,v in zip(tasks,d,strict=True) if k!="piractive"),
                              low2=lo[0],high2=hi[0],remove1=hi[1],remove2=hi[2],holm6=None))
        if rep=="all" and family!="clock":
            for j,a in holm({i:v["p"] for i,v in enumerate(group)}).items():
                group[j]["holm"] = a
        out.extend(group)
    if rep=="all":
        for j,a in holm({i:v["p"] for i,v in enumerate(out) if v["group"] in ("first","cpu")}).items():
            out[j]["holm6"] = a
    return out


def measurement(item,fields):
    score = item["score"]
    if "display" not in item:
        return dict(**{k:score[k] for k in ("loss","auc","brier")},
                    **{k:None for k in ("frac","error","active","reserve","signed","fixed05","fixed10","free05","free10")})
    game = item["display"]
    return dict(**{k:score[k] for k in ("loss","auc","brier")},
                frac=game["size"]/(32*fields),error=game["error"],
                **{f:game[f]/(96 if f in ("reserve","signed") else 32)
                   for f in ("active","reserve","signed","fixed05","fixed10","free05","free10")})


def interactive():
    doc,rows,_ = inputs()
    panel = tables()["panel"]
    index = {(r["task"],r["split"],r["model"],r["rule"]):r for r in panel}
    def item(t,j,m):
        keys = ("loss","auc","brier","cpu","trees","frac","fixed10","free10")
        pools = {a:{k:index[t,j,m,a][k] for k in keys} for a in l.policies(m)}
        return dict(best=rows[t,j,m]["best"],pools=pools)
    return {t:dict(n=[s["n"] for s in g],width=g[0]["width"],fields=fields(g[0]),
                   models={m:[item(t,j,m) for j in l.REPS] for m in l.MODES})
            for t,g in doc["meta"].items()}


METRICS = ("loss","auc","brier","trees","cpu_a","cpu_b","cpu","pred","explain","frac",
           "active","reserve","signed","fixed05","fixed10","free05","free10","afford","slot")
COUNTS = ("nodes","pairs","xor","continued","parents","level_count","offers","mixed","multiple",
          "first_xor","best","selected","gain","modified","edits","partner_only","pair_changes","changed_levels")


def aggregate(rows,keys):
    for k in keys:
        l.require(all((r[k] is None)==(rows[0][k] is None) for r in rows),"Missing value pattern")
    return {k:mean(r[k] for r in rows) if rows[0][k] is not None else None for k in keys}


def prices(key,row):
    path = row["segments"]
    def edits(cost):
        return next(v["edits"] for v in reversed(path) if Fraction(v["start"])<=cost)
    changes = sum(a["partner"]!=b["partner"] and b["partner"] is not None
                  for a,b in zip(path,path[1:]))
    out = dict(**key,depth=row["depth"],parents=row["parents"],pieces=len(path),
               switches=changes,axis=int(path[-1]["mask"]==12),trained=row["edits"],
               **{f"edits{v}":edits(v) for v in (0,1,2,4)},limit=path[-1]["edits"],
               last=float(Fraction(path[-1]["start"])))
    detail = [dict(**key,part=i,start=v["start"],price=float(Fraction(v["start"])),edits=v["edits"],
                   score=v["score"],mask=v["mask"],column=(v["partner"] or [None,None])[0],
                   cut=(v["partner"] or [None,None])[1]) for i,v in enumerate(path)]
    return out,detail


@lru_cache(maxsize=1)
def tables():
    doc,rows,fits = inputs()
    jobs = json.loads(l.LOCK.read_bytes())["jobs"]
    panel,trials,trees,design,limits,exposed = [],[],[],[],[],[]
    checks,segments = [],[]
    index = {}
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
        keys = {item["index"]:r for r,item in enumerate(e["entries"])}
        ca,cb = (budget.times(v,i) for i in (0,1))
        clock = e["clock"][0]
        for i,z in enumerate(v["paths"]):
            trials.append(dict(**key,slot=i+1,cpu_a=v["clock"][0]["train"][i]/1.e9,
                               cpu_b=v["clock"][1]["train"][i]/1.e9,cumulative=max(ca[i],cb[i])/1.e9,
                               tried=len(z["curve"]),at_cap=int(len(z["curve"])==l.CAP),
                               winner=choices["winners"][i]+1,**{f:z[f] for f in ("rounds","kept","best","checked")}))
        for item in e["entries"]:
            i = item["index"]
            index[t,j,m,i] = item
            if m=="template":
                measurement_row,lines = prices(key,item["price"])
                checks.append(measurement_row)
                segments.extend(lines)
            exposed.append(dict(**key,slot=i+1,**measurement(item,fields(doc["meta"][t][j]))))
            if m not in (*l.LIBS,l.IF):
                trees.append(dict(**key,slot=i+1,**{f:item["structure"].get(f) for f in COUNTS}))
        for a in l.policies(m):
            count,i = choices["count"][a],choices["idx"][a]
            q = keys[i]
            metrics = measurement(e["entries"][q],fields(doc["meta"][t][j]))
            x,y = ca[count-1],cb[count-1]
            price = {"earlier":x,"later":y}.get(a,max(x,y))
            if a in ("cpu","five"):
                cap = plan["cap" if a=="cpu" else "cap5"]
                l.require(price<=cap and (count==l.slots(m) or max(ca[count],cb[count])>cap),"Prefix cost")
                limits.append(dict(**key,rule=a,cap=cap/1.e9,spent=price/1.e9,left=(cap-price)/1.e9,
                                   afford=count,slot=i+1,full=int(count==l.slots(m)),
                                   change=int(choices["idx"]["earlier"]!=choices["idx"]["later"]) if a=="cpu" else None,
                                   leader=int(max(ca[l.FLOOR-1],cb[l.FLOOR-1])==cap)))
            panel.append(dict(**key,rule=a,afford=count,slot=i+1,**metrics,
                              trees=v["paths"][i]["kept"],cpu_a=x/1.e9,cpu_b=y/1.e9,cpu=price/1.e9,
                              pred=clock["predict"][q]/1.e9,explain=None if m==l.IF else clock["explain"][q]/1.e9))
    sources,summary,tests,counts = [],[],[],[]
    for m in l.MODES:
        if m not in (*l.LIBS,l.IF):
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
                                    max_error=None if m==l.IF else max(r["error"] for r in group)))
        tests.extend(paired(values,rep,tasks))
    for r in tests:
        for field in ("remove1","remove2"):
            r[field] = tasks[r[field]]
    curve = sensitivity.sweep(jobs,index,"cpu")
    for name,v in sensitivity.sweep(jobs,index,"five").items():
        curve[name].extend(v)
    for r in (v for v in tests if v["rep"]=="all" and v["group"] in ("cpu","expanded")):
        p = next(z for z in curve["profiles"] if z["rival"]==r["rival"] and z["rule"]==r["rule"])
        l.require(p["lo"]==p["hi"] and abs(p["lo"]-r["delta"])<1.e-12
                  and p["min_wins"]==p["max_wins"]==r["wins"],"Time-zero check")
    return dict(design=design,trials=trials,panel=panel,sources=sources,summary=summary,
                paired=tests,topology=trees,counts=counts,limits=limits,incumbents=exposed,
                prices=checks,segments=segments,**curve)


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
