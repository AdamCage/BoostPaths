"""Reproduce the external scores, trial costs and uncertainty summaries with Python alone."""
import csv
from io import StringIO
from functools import lru_cache
from math import comb
from pathlib import Path
from statistics import mean,median
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.guarded247 import ledger as l, records

EPS = 1.e-12
FOCUS = (("primary","first",tuple((m,"first") for m in l.LIBS)),
         ("secondary","guard",tuple((m,r) for r in ("guard","best") for m in l.LIBS)
          +(("flat","first"),("flat","best"))),
         ("control","guard",tuple(("flat",r) for r in ("mean","stack","free","double","hard"))))


def render(rows):
    out = StringIO()
    w = csv.DictWriter(out,fieldnames=tuple(rows[0]),lineterminator="\n")
    w.writeheader()
    for r in rows:
        l.require(r.keys()==rows[0].keys(),"Columns")
        w.writerow({k:format(v,".13g") if isinstance(v,float) else v for k,v in r.items()})
    return out.getvalue().encode("utf-8")


@lru_cache(maxsize=1)
def inputs():
    return records.verify()


def sign_test(wins,losses):
    n = wins+losses
    return min(1.,sum(comb(n,k) for k in range(min(wins,losses)+1))*2/(2**n))


def holm(values):
    out = {}
    bound = 0.
    for j,k in enumerate(sorted(values,key=values.get)):
        bound = max(bound,min(1.,(len(values)-j)*values[k]))
        out[k] = bound
    return out


def fields(info):
    return len(set(info["groups_x"]))


def interactive():
    doc,rows,fits = inputs()
    def entry(k,p):
        v,r = rows[k],fits[k]
        pools = {a:{**{f:v["pools"][a][f] for f in ("weights","clean","worst")},
                    **{f:r["scores"][a][f] for f in ("loss","auc","brier")}} for a in l.RULES}
        return dict(k=v["k"],pools=pools,
                    display={a:dict(frac=b["size"]/(32*p),fixed10=b["fixed10"]/32)
                             for a,b in r["display"].items()})
    return {t:dict(n=[s["n"] for s in g],width=g[0]["width"],fields=fields(g[0]),
                   models={m:[entry((t,j,m),fields(s)) for j,s in enumerate(g)] for m in l.MODES})
            for t,g in doc["meta"].items()}


def aggregate(rows,keys):
    return {f:mean(r[f] for r in rows) for f in keys}


def comparison(k,a,b):
    d = [x-y for x,y in zip(a,b,strict=True)]
    w,z = sum(x< -EPS for x in d),sum(x>EPS for x in d)
    loo = [mean(d[:i]+d[i+1:]) for i in range(len(d))]
    return dict(group=k,wins=w,ties=len(d)-w-z,losses=z,delta=mean(d),median=median(d),
                low=min(loo),high=max(loo),p=sign_test(w,z),holm=None)


def paired(values,rep):
    out = []
    def add(family,a,m,b):
        left,right = values["flat",a],values[m,b]
        row = dict(rep=rep,left=a,rival=m,right=b,**comparison(family,left,right))
        out.append(row)
        return row
    for family,a,pairs in FOCUS:
        batch = [add(family,a,m,b) for m,b in pairs]
        if rep=="all" and family!="control":
            for j,h in holm({i:v["p"] for i,v in enumerate(batch)}).items():
                batch[j]["holm"] = h
    for a in ("first","best","guard"):
        add("ablation",a,"jump",a)
    return out


def profile(key,result,guard,n):
    for mode,group in result.items():
        for i,v in enumerate(group):
            lo,hi = v["lo"],v["hi"]
            def classify(a,b):
                if lo is None or lo>b:
                    return "stable"
                return "failure" if hi<=a else "uncertain"
            yield dict(**key,query=i,regime=mode,lo=lo,hi=hi,opt_lo=guard["lower"],
                       opt_hi=guard["cost"],allowance=1./n,zero=classify(0.,0.),
                       unit=classify(guard["lower"]+1./n,guard["cost"]+1./n),
                       at_center=int(lo is None or v["solved"]>0),
                       **{f:v[f] for f in ("contrasts","crossing","solved")})


METRICS = ("loss","auc","brier","delta","harm","hurt","worst","clean","changed","mixed",
           "trees","cpu_a","cpu_b","cpu_max","solver_a","solver_b","pred","explain")
EXPLAIN = ("frac","active","reserve","signed","fixed05","fixed10","free05","free10")


@lru_cache(maxsize=1)
def tables():
    doc,rows,fits = inputs()
    panel,trials,games,trees,bounds,design = [],[],[],[],[],[]
    for t,parts in doc["meta"].items():
        for j,s in enumerate(parts):
            design.append(dict(task=t,split=j,columns=s["width"],fields=fields(s),
                               **dict(zip(("train","valid","test"),s["n"])),
                               **dict(zip(("train_y","valid_y","test_y"),s["positive"])),
                               distinct_tests=len({i["groups"][2] for i in parts})))
    for k,v in rows.items():
        t,j,m = k
        info = doc["meta"][t][j]
        e = fits[k]
        c,d = v["clock"][0],e["clock"][0]
        key = dict(task=t,split=j,model=m)
        if m=="flat":
            bounds.extend(profile(key,e["joint"],v["pools"]["guard"],info["n"][1]))
        for i,z in enumerate(v["paths"]):
            trials.append(dict(**key,slot=i+1,cpu_a=c["train"][i]/1.e9,cpu_b=d["train"][i]/1.e9,
                               tried=len(z["curve"]),at_cap=int(len(z["curve"])==l.CAP),
                               **{f:z[f] for f in ("rounds","kept","best","checked")},
                               adverse=v["vertices"][i]))
        for a in l.RULES:
            p = v["pools"][a]
            w = p["weights"]
            used = [i for i in range(3) if w[i]>0.]
            r = e["scores"][a]
            delta = r["loss"]-e["scores"]["first"]["loss"]
            count = 1 if a=="first" else 3
            ca,cb = (sum(clock["train"][:count])/1.e9 for clock in (c,d))
            panel.append(dict(**key,rule=a,k=v["k"],w0=w[0],w1=w[1],w2=w[2],
                              **{f:r[f] for f in ("loss","auc","brier")},
                              delta=delta,harm=max(delta,0.),hurt=int(delta>EPS),
                              **{f:p[f] for f in ("worst","clean","free","strong","edits")},
                              gap=p["cost"]-p["lower"] if "lower" in p else None,
                              rays=p.get("rays"),changed=int(w[1]+w[2]>0.),mixed=int(len(used)>1),
                              trees=sum(v["paths"][i]["kept"] for i in used),
                              cpu_a=ca,cpu_b=cb,cpu_max=max(ca,cb),
                              solver_a=c["pool"].get(a,0)/1.e9,solver_b=d["pool"].get(a,0)/1.e9,
                              pred=sum(d["predict"][i] for i in used)/1.e9,
                              explain=sum(d["explain"][i] for i in used)/1.e9))
        for a in l.DISPLAY:
            g = e["display"][a]
            games.append(dict(**key,rule=a,fields=fields(info),frac=g["size"]/(32*fields(info)),
                              error=g["error"],**{f:g[f]/(96 if f in ("reserve","signed") else 32)
                                                 for f in EXPLAIN[1:]}))
            if m not in l.LIBS:
                h = e["topology"][a]
                built = a=="guard"
                trees.append(dict(**key,rule=a,**{f:h[f] for f in ("nodes","pairs","xor","continued")},
                                  score_error=e["identity"] if built else None,
                                  game_error=e["attribution"] if built else None,
                                  **{f:d[f]/1.e9 if built else None for f in
                                     ("compile","compiled_predict","compiled_explain")}))
    sources,summary,tests,attrib,cert = [],[],[],[],[]
    for rep in ("all",*l.REPS):
        values = {}
        for m in l.MODES:
            for a in l.RULES:
                group = [r for r in panel if r["model"]==m and r["rule"]==a and
                         (rep=="all" or r["split"]==rep)]
                group_by = [dict(task=t,model=m,rule=a,
                                 **aggregate([r for r in group if r["task"]==t],METRICS))
                            for t in doc["meta"]]
                if rep=="all":
                    sources.extend(group_by)
                values[m,a] = [r["loss"] for r in group_by]
                summary.append(dict(rep=rep,model=m,rule=a,**aggregate(group_by,METRICS)))
                if a in l.DISPLAY:
                    game = [r for r in games if r["model"]==m and r["rule"]==a and
                            (rep=="all" or r["split"]==rep)]
                    attrib.append(dict(rep=rep,model=m,rule=a,**aggregate(game,EXPLAIN),
                                       max_error=max(r["error"] for r in game)))
        tests.extend(paired(values,rep))
    for mode in ("original","preserve","free"):
        g = [r for r in bounds if r["regime"]==mode]
        cert.append(dict(regime=mode,n=len(g),infinite=sum(r["lo"] is None for r in g),
                         **{f:sum(r[f] for r in g) for f in ("at_center","contrasts","crossing","solved")},
                         **{f+"_"+q:sum(r[f]==q for r in g) for f in ("zero","unit")
                            for q in ("stable","failure","uncertain")}))
    return dict(design=design,trials=trials,panel=panel,sources=sources,summary=summary,paired=tests,
                explanations=games,attribution=attrib,topology=trees,joint=bounds,certificates=cert)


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
