"""Reproduce the external scores, cost curves and uncertainty summaries with Python alone."""
import csv
from io import StringIO
from functools import lru_cache
import itertools
from math import comb
from pathlib import Path
from statistics import mean,median
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.capped246 import ledger as l, records

TITLES = dict(mot="Техосмотры",fanrpm="Вентилятор",metropt="Компрессор",pgcb="Энергосистема",
              i94flow="Поток на I-94",ndvi="Спутниковые наблюдения",ijcnn1="Зажигание",
              svmguide1="Астрофизика",nba="Матчи NBA",txhousing="Продажи жилья",clarklake="Метро Чикаго")
BASIC = (*l.MODES,"relay")
EPS = 1.e-12
FOCUS = (("flat","jump"),*(("flat",m) for m in l.LIBS),
         ("relay","flat"),("relay","flat_global"),*(("relay",m+"_global") for m in l.LIBS))
SCENARIOS = ("matched","three","twelve","one","two","first")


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


def metric(p):
    return "global_cal" if l.kind(p)=="global" else l.kind(p)


def state(t,p,e,rows,fits):
    k = (t,l.mode(p),e["winner"])
    r = rows[k]
    a = fits[k]["scores"][metric(p)]
    return dict(used=e["used"],winner=e["winner"]+1,
                both=e["both"]/1.e9,one=e["one"]/1.e9,two=e["two"]/1.e9,
                loss=a["loss"],auc=a["auc"],brier=a["brier"],rounds=r["rounds"],valid=r["best"])


def interactive():
    book,rows,fits,meta = inputs()
    return {t:dict(title=TITLES[t],n=meta[t]["n"],cap=b["cap"]/1.e9,start=b["start"]/1.e9,
                   paths={p:[state(t,p,e,rows,fits) for e in h["line"]]
                          for p,h in b["policies"].items()}) for t,b in book.items()}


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


def curve_bounds(a,b,start,cap,lookup):
    times = sorted({start,cap,*(r["both"] for r in a+b if start<r["both"]<cap)})
    values = [lookup(0,l.pick(a,t))-lookup(1,l.pick(b,t)) for t in times]
    weights = [q-p for p,q in zip(times,times[1:])]+[0]
    if cap==start:
        weights = [1]
    total = sum(weights)
    return dict(average=sum(w*x for w,x in zip(weights,values))/total,
                winning_share=sum(w for w,x in zip(weights,values) if x < -EPS)/total,
                minimum=min(values),maximum=max(values),points=len(times))


def possible(line,budget):
    """Sharp supported prefixes if the completion times can move by ten percent."""
    out = []
    for i,r in enumerate(line):
        if 9*r["both"]>10*budget:
            break
        if i+1==len(line) or (11*line[i+1]["both"]>10*budget and r["both"]<line[i+1]["both"]):
            out.append(r)
    return out


def comparisons(book,rows,fits):
    for t,b in book.items():
        for left,right in FOCUS:
            pa,pb = [b["policies"][m]["line"] for m in (left,right)]
            def loss(j,e):
                return state(t,(left,right)[j],e,rows,fits)["loss"]
            areas = curve_bounds(pa,pb,b["start"],b["cap"],loss)
            group = [[loss(j,e) for e in possible(line,b["cap"])] for j,line in enumerate((pa,pb))]
            yield dict(task=t,left=left,right=right,**areas,
                       supported=11*max(pa[0]["both"],pb[0]["both"])<=10*b["cap"],
                       low=min(group[0])-max(group[1]),high=max(group[0])-min(group[1]))


def by_policy(book,rows,fits):
    for t,b in book.items():
        for p in l.POLICIES:
            s = b["policies"][p]
            for scenario in SCENARIOS:
                idx = 1 if scenario=="first" else s["choices"][scenario]
                r = s["line"][idx-1]
                clock = scenario if scenario in ("one","two") else "both"
                cpu = r[clock]/1.e9
                cap = b["cap"]/1.e9
                yield dict(task=t,policy=p,scenario=scenario,cap=cap,cpu=cpu,
                           share=cpu/cap,**state(t,p,r,rows,fits))


def summary(panel):
    for sc in SCENARIOS:
        for p in l.POLICIES:
            g = [r for r in panel if r["scenario"]==sc and r["policy"]==p]
            l.require(len(g)==len(l.TASKS),"Summary length")
            yield dict(policy=p,scenario=sc,**{v:mean(r[v] for r in g)
                       for v in ("loss","auc","brier","cpu","share","used","rounds")},
                       saturated=sum(r["used"]==l.N for r in g),
                       median_share=median(r["share"] for r in g))


def paired(panel):
    values = {(r["task"],r["policy"],r["scenario"]):r["loss"] for r in panel}
    result = []
    for sc in SCENARIOS:
        for a,b in FOCUS:
            diffs = [values[t,a,sc]-values[t,b,sc] for t in l.TASKS]
            wins = sum(d< -EPS for d in diffs)
            losses = sum(d>EPS for d in diffs)
            others = [mean(diffs[:i]+diffs[i+1:]) for i in range(len(diffs))]
            result.append(dict(scenario=sc,left=a,right=b,delta=mean(diffs),median=median(diffs),
                               wins=wins,losses=losses,ties=len(diffs)-wins-losses,
                               passes=int(mean(diffs)<-EPS and 2*wins>len(diffs)),
                               loo_low=min(others),loo_high=max(others),
                               p=sign_test(wins,losses),holm=None))
    primary = {r["right"]:r for r in result if r["scenario"]=="matched"
               and r["left"]=="flat" and r["right"] in l.LIBS}
    for b,x in holm({k:r["p"] for k,r in primary.items()}).items():
        primary[b]["holm"] = x
    return result


def index(t,p,book):
    s = book[t]["policies"][p]
    return (t,l.mode(p),s["line"][s["choices"]["matched"]-1]["winner"])


def explanations(book,fits,meta):
    for t,p in itertools.product(l.TASKS,BASIC):
        k = index(t,p,book)
        z = fits[k]["display"][p]
        yield dict(task=t,policy=p,slot=k[2]+1,frac=z["size"]/(32*meta[t]["width"]),
                   active=z["active"],half=z["half"]/96,reserve=z["reserve"]/96,
                   signed=z["signed"]/96,error=z["error"],
                   **{f"{mode}_{i}":z[mode]["stable"][j]/32 for mode in ("fixed","moving")
                      for i,j in (("05",2),("10",3))})


def joint_tables(book,fits):
    for t in l.TASKS:
        item = fits[index(t,"relay",book)]["joint"]
        for regime in ("original","preserve","free"):
            for i,b in enumerate(item[regime]):
                lo = float("inf") if b["lower"] is None else b["lower"]
                hi = float("inf") if b["upper"] is None else b["upper"]
                yield dict(task=t,query=i+1,regime=regime,lo=b["lower"],hi=b["upper"],
                           solved=b["solved"],contrasts=b["contrasts"],transfer=b.get("transfer"),
                           stable_01=int(lo>.1),stable_1=int(lo>1.),
                           uncertain_01=int(lo<=.1<hi),uncertain_1=int(lo<=1.<hi))


def controls(book,rows,fits):
    for t in l.TASKS:
        k = index(t,"flat",book)
        i = index(t,"relay",book)
        g,f = fits[k],fits[i]
        a,c,d,e = rows[i]["cal"]["relay"]["theta"]
        yield dict(task=t,flat_slot=k[2]+1,relay_slot=i[2]+1,
                   **{s:g["scores"][s]["loss"] for s in ("before","through","skip","raw")},
                   common_raw=f["scores"]["raw"]["loss"],common_global=f["scores"]["global_cal"]["loss"],
                   local=f["depth"]["local"]["loss"],pooled=f["depth"]["pooled"]["loss"],
                   relay=f["scores"]["relay"]["loss"],shift=a,main=1+c,entry=1+c+d,tail=1+c+e,
                   **{s:g["tree"][s] for s in ("nodes","pairs","xor","first","below","continued")},
                   identity=f["identity"])


def trials(rows):
    for (t,m,i),r in rows.items():
        one,two = r["clock"]
        yield dict(task=t,method=m,slot=i+1,evaluated=len(r["curve"]),rounds=r["rounds"],
                   trees=r["kept"],valid=r["best"],error=abs(r["checked"]-r["best"]),
                   one=one["raw"]/1.e9,two=two["raw"]/1.e9,
                   global_one=one["global"]/1.e9,global_two=two["global"]/1.e9,
                   relay_one=one["relay"]/1.e9 if m=="flat" else None,
                   relay_two=two["relay"]/1.e9 if m=="flat" else None)


def aggregate(rows,keys):
    return {f:mean(r[f] for r in rows) for f in keys}


def tables():
    book,rows,fits,meta = inputs()
    panel = list(by_policy(book,rows,fits))
    interp = list(explanations(book,fits,meta))
    joint = list(joint_tables(book,fits))
    sensitivity = list(comparisons(book,rows,fits))
    overall = []
    for p in BASIC:
        g = [r for r in interp if r["policy"]==p]
        overall.append(dict(policy=p,max_error=max(r["error"] for r in g),
                             **aggregate(g,("frac","half","reserve","signed","moving_05","moving_10",
                                            "fixed_05","fixed_10"))))
    joint_summary = []
    for name in ("original","preserve","free"):
        g = [r for r in joint if r["regime"]==name]
        joint_summary.append(dict(regime=name,n=len(g),
                                  **{f:sum(r[f] for r in g) for f in ("stable_01","stable_1",
                                  "uncertain_01","uncertain_1","solved","contrasts")}))
    robust = []
    for left,right in FOCUS:
        g = [r for r in sensitivity if r["left"]==left and r["right"]==right]
        robust.append(dict(left=left,right=right,
                      **aggregate(g,("average","winning_share","minimum","maximum","low","high")),
                      supported=sum(r["supported"] for r in g),
                      invariant_wins=sum(r["high"]< -EPS for r in g),
                      invariant_losses=sum(r["low"]>EPS for r in g)))
    return dict(trials=list(trials(rows)),panel=panel,summary=list(summary(panel)),paired=paired(panel),
                sensitivity=sensitivity,robust=robust,controls=list(controls(book,rows,fits)),
                explanations=interp,attribution=overall,joint=joint,certificates=joint_summary)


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
