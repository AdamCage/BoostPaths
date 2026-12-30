"""Rebuild the fixed-horizon comparisons from both journals using Python -BS."""
import csv
from io import StringIO
import json
from math import isfinite
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.horizon244 import check
from research.canopy243.check import (_nat,_keys,_require as require,_hex,_triples,_sorted,
                                      MODELS,NEW,OWN,LIBS,CASES,SEEDS)


OUT = ROOT/"results/244"
METHODS = (*MODELS,"select")
RIVALS = ("axis",*LIBS)
BUDGETS = ("0","025","05","10","25","50","100")
MAIN = ("logloss","auc","brier","rounds","cpu","predict","explain","fraction90",
        "half_top3","mask_win","short","delta","rounds384","changed_choice",
        "changed_length","changed_prediction","overlap384","signed384")
QUALITY = ("size","half","reserve","signed","mask","approx","approx_signed",
           "moving_area","fixed_area",*(prefix+"_"+r for prefix in ("moving","fixed") for r in BUDGETS))


def common(a,b):
    count,signed = 0,0
    for u,v in zip(a,b,strict=True):
        count += len({abs(i) for i in u if i} & {abs(i) for i in v if i})
        signed += len((set(u)&set(v))-{0})
    return count,signed


def _radii(key,t):
    _keys(t,"stable capped vertices edges max_dual_error probes dual_checks",key)
    c = t["stable"]
    require(len(c)==7 and all(_nat(i) and i<=32 for i in c) and sorted(c,reverse=True)==c
            and _nat(t["vertices"]) and t["vertices"]>=1 and _nat(t["edges"])
            and _nat(t["probes"]) and _nat(t["dual_checks"])
            and c[0]-c[-1]<=t["dual_checks"]<=32-c[-1]
            and t["dual_checks"]<=t["probes"]<=29*t["dual_checks"]
            and 0<=t["max_dual_error"]<=1.e-8 and c[-1]<=t["capped"]<=32.,key,"TV audit")
    limits = (0.,.025,.05,.1,.25,.5,1.)
    lo = sum((b-a)*c[i+1] for i,(a,b) in enumerate(zip(limits,limits[1:])))
    hi = sum((b-a)*c[i] for i,(a,b) in enumerate(zip(limits,limits[1:])))
    require(lo-1.e-9<=t["capped"]<=hi+1.e-9,key,"area bounds")


def validate_game(r,g):
    key = r["task"],r["seed"],r["model"]
    a,m,d = r["attribution"],key[-1],r["meta"]["groups"]
    _keys(g,"task seed model hash design game_hash top size_sum active mask_points error "
          "base_error half_hits reserve_hits reserve_signed approx_hits approx_signed moving fixed",key)
    require((g["task"],g["seed"],g["model"])==key and g["design"]==a["design"]
            and _hex(g["game_hash"]) and _hex(g["hash"]),key,"exact design")
    _triples(key,g["top"],d)
    require(all(_nat(g[k]) for k in ("active","size_sum","half_hits","mask_points",
                                     "reserve_hits","reserve_signed","approx_hits","approx_signed"))
            and g["half_hits"]<=96 and g["reserve_signed"]<=g["reserve_hits"]<=96
            and g["mask_points"]<=4096 and g["active"]<=32
            and g["active"]+d*(32-g["active"])<=g["size_sum"]<=32*d
            and common(g["top"],a["top"])==(g["approx_hits"],g["approx_signed"]),key,"hits")
    tol = 5.e-4 if m=="xgboost" else 1.e-8
    require(all(0<=g[k]<=tol for k in ("error","base_error")),key,"reconstruction")
    if m in OWN:
        require((g["top"],g["size_sum"],g["hash"])==
                (a["native_top"],a["native_size"],a["native_hash"]),key,"native consistency")
    for test in ("moving","fixed"):
        _radii(key,g[test])
    x,y = g["moving"],g["fixed"]
    require(x["vertices"]==70 and x["capped"]<=y["capped"]+1.e-8 and
            all(i<=j for i,j in zip(x["stable"],y["stable"],strict=True)),key,"TV order")


def _member(rows,t,s,m):
    if m!="select":
        return rows[t,s,m]
    return min((rows[t,s,k] for k in ("canopy","free")),key=lambda r:r["details"]["path_losses"][0])


def _cpu(rows,r,m):
    c = r["cpu"]
    if m!="select":
        return c["full_ns"]/1.e9
    return (c["refit_ns"]+sum(sum(rows[r["task"],r["seed"],k]["cpu"]["search_ns"])
                              for k in ("canopy","free")))/1.e9


def _scores(t,s,m,before,after):
    a,b = [_member(x,t,s,m) for x in (before,after)]
    u,v = a["details"],b["details"]
    attr = b["attribution"]
    hits,signed = common(a["attribution"]["top"],attr["top"])
    choice = (u["indices"],a["model"])!=(v["indices"],b["model"])
    selected_index = v["indices"][0] + (2 if m=="select" and b["model"]=="free" else 0)
    return dict(task=t,seed=s,model=m,winner=b["model"],choice=selected_index,
                logloss=b["logloss"],auc=b["auc"],brier=b["brier"],rounds=v["rounds"][0],
                cpu=_cpu(after,b,m),predict=b["cpu"]["predict_ns"]/1.e9,
                explain=b["cpu"]["explain_ns"]/1.e9,fraction90=attr["size_sum"]/(32*b["meta"]["groups"]),
                half_top3=attr["half_hits"]/96,mask_win=attr["mask_points"]/4096,
                short=a["logloss"],delta=b["logloss"]-a["logloss"],rounds384=u["rounds"][0],
                changed_choice=int(choice),changed_length=int(u["rounds"]!=v["rounds"]),
                changed_prediction=int(a["pred_hash"]!=b["pred_hash"]),
                overlap384=hits/96,signed384=signed/96)


def _exact(t,s,m,r,g):
    result = dict(task=t,seed=s,model=m,winner=r["model"],size=g["size_sum"]/(32*r["meta"]["groups"]),
                  half=g["half_hits"]/96,reserve=g["reserve_hits"]/96,signed=g["reserve_signed"]/96,
                  mask=g["mask_points"]/4096,approx=g["approx_hits"]/96,approx_signed=g["approx_signed"]/96,
                  error=max(g["error"],g["base_error"]),vertices=g["fixed"]["vertices"])
    for kind in ("moving","fixed"):
        result[kind+"_area"] = g[kind]["capped"]/32
        for label,count in zip(BUDGETS,g[kind]["stable"],strict=True):
            result[kind+"_"+label] = count/32
    return result


def aggregate(rows,fields,mode):
    result = []
    for t in (*NEW,"jannis","mean"):
        group = [r for r in rows if r["task"]==t or (t=="mean" and r["task"] in NEW)]
        tasks = [t] if t!="mean" else NEW
        for m in METHODS:
            selected = [r for r in group if r["model"]==m]
            point = dict(task=t,model=m)
            for k in fields:
                point[k] = mean(mean(r[k] for r in selected if r["task"]==name) for name in tasks)
            if mode=="score":
                point["reached_cap"] = sum(r["rounds"]==1536 for r in selected)
                point["selected_free"] = sum(r["winner"]=="free" for r in selected)
                point["n"] = len(selected)
            else:
                point["max_error"] = max(r["error"] for r in selected)
            result.append(point)
    if mode=="score":
        for r in result:
            others = [o["logloss"] for o in result if o["task"]==r["task"] and o["model"] in MODELS]
            r["rank7"] = (1+sum(v<r["logloss"] for v in others)+
                          (sum(v==r["logloss"] for v in others)-1)/2) if r["model"] in MODELS else ""
        for r in result:
            if r["model"]=="select" or r["task"]!="mean":
                r["mean_rank7"] = ""
                continue
            r["mean_rank7"] = mean(o["rank7"] for o in result
                                   if o["task"] in NEW and o["model"]==r["model"])
    return result


def _path(row):
    d = row["details"]
    index = d["indices"][0]
    best = d["trials"][index]
    return dict(task=row["task"],seed=row["seed"],model=row["model"],
                count=len(d["trials"]),extended=sum(t["evaluated"]>384 for t in d["trials"]),
                exhausted=sum(t["evaluated"]==1536 for t in d["trials"]),index=index,
                steps=best["rounds"],evaluated=best["evaluated"],
                **{"best"+str(limit):min(min(tr["curve"][:limit]) for tr in d["trials"])
                   for limit in (96,192,384,512,768,1024,1280,1536)})


def _contrast(summary):
    index = {(r["task"],r["model"]):r for r in summary}
    for model in ("canopy","select"):
        for t in (*NEW,"jannis","mean"):
            a = index[t,model]
            for rival in RIVALS:
                b = index[t,rival]
                d1,d2 = a["short"]-b["short"],a["logloss"]-b["logloss"]
                yield dict(task=t,model=model,rival=rival,delta384=d1,delta1536=d2,
                           change=d2-d1,win384=int(d1< -1.e-12),win1536=int(d2< -1.e-12))


def tables():
    rows = check.check_runs()
    games = [json.loads(z,object_pairs_hook=_sorted) for z in (OUT/"exact.jsonl").read_bytes().splitlines()]
    before = dict(zip(check.KEYS,check._before(),strict=True))
    after = dict(zip(check.KEYS,rows,strict=True))
    exact = dict(zip(check.KEYS,games,strict=True))
    audits = {}
    for key,r in after.items():
        g = exact[key]
        validate_game(r,g)
        ident = check._refit(r)
        proof = {f:v for f,v in g.items() if f!="seed"}
        require(audits.setdefault(ident,proof)==proof,key,"Different identical-game audit")
    folds,measures,budgets,stable,gates = [],[],[],[],[]
    for t,s in CASES:
        for m in METHODS:
            r = _member(after,t,s,m)
            g = exact[t,s,r["model"]]
            folds.append(_scores(t,s,m,before,after))
            measures.append(_exact(t,s,m,r,g))
            if m in OWN:
                gates.append(dict(task=t,seed=s,model=m,**r["details"]["stats"]))
            if m in LIBS:
                cpu = _cpu(after,r,m)
                floor = _cpu(after,after[t,s,"canopy"],"canopy")
                budgets.append(dict(task=t,seed=s,model=m,trials=len(r["details"]["trials"]),
                                    cpu=cpu,canopy=floor,ratio=cpu/floor,met=int(cpu>=floor)))
            if t!="jannis" and s==SEEDS[1]:
                a = _member(after,t,SEEDS[0],m)
                b = exact[t,SEEDS[0],a["model"]]
                require(g["design"]==b["design"],"Unmatched repetition")
                x,y = common(a["attribution"]["top"],r["attribution"]["top"])
                u,v = common(b["top"],g["top"])
                stable.append(dict(task=t,model=m,same_predictions=int(a["pred_hash"]==r["pred_hash"]),
                                   permutation=x/96,permutation_signed=y/96,exact=u/96,exact_signed=v/96))
    summary = aggregate(folds,MAIN,"score")
    return dict(folds=folds,summary=summary,contrasts=list(_contrast(summary)),paths=list(map(_path,rows)),
                budget=budgets,gates=gates,reference=measures,explanations=aggregate(measures,QUALITY,"audit"),
                stability=stable)


def encode(rows):
    text = StringIO()
    writer = csv.DictWriter(text,fieldnames=rows[0].keys(),lineterminator="\n")
    writer.writeheader()
    for r in rows:
        if not all(isfinite(v) for v in r.values() if isinstance(v,float)):
            raise ValueError("Nonfinite summary")
        writer.writerow({k:format(v,".12g") if isinstance(v,float) else v for k,v in r.items()})
    return text.getvalue().encode()


def verify(build=False):
    data = tables()
    for name,rows in data.items():
        path = OUT/(name+".csv")
        blob = encode(rows)
        if build:
            with path.open("xb") as f:
                f.write(blob)
        require(path.read_bytes()==blob,"Changed "+name)
    return len(data)


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--build"]),"Arguments")
    print("Validated",verify(sys.argv[1:]==["--build"]),"summary tables.")
