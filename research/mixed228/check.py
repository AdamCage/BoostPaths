"""Audit mixed additive and regime outcomes, paired games and ablations."""
from hashlib import sha256
from itertools import product
from math import isfinite, log, sqrt
from statistics import mean, stdev
from pathlib import Path
import sys

if __name__=="__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

from research.conditional219 import check as old
from research.confirm143.check_scale import _protocol
from research.confirm143.check_bench import _csv
from research.joint115.verify import archive, close, require, student
from research.switch222.check import _rule
from research.suite169.check import _hashes


CASES = ("mixed","dominant")
MODELS = ("all","scaled","pair","direct","catboost","lightgbm","xgboost","switch")
SEEDS = tuple(range(228011,228027))
FIXTURE = "805ad58a0c007d6d572caaf1d7cddfe251eb9e50001401e5ea1357c312f71cb5"
FIELDS = ("risk","observed","error","bayes","noise","exact","off","experts","found",
          "weight","kept","next","pair","switch","contrast","cpu")


def own(r,key,base):
    t,s,m = key
    _hashes(r," ".join(old.DIGESTS),key)
    require(r["stages"]==[] and len(r["weights"])==len(r["rounds"])==6 and
            all(type(n) is int and 1<=n<=128 for n in r["rounds"]) and
            all(0<=w<=1 for w in r["weights"]) and abs(sum(r["weights"])-1)<1e-12,key)
    require(all(isfinite(r[k]) and r[k]>=0 for k in old.FIELDS+old.EXACT),key)
    close(r["risk"]-r["bayes"],r["excess"])
    e,v,a = r["error"],r["exact"],r["approximation"]
    require(e+1e-12>=r["off"] and v+1e-12>=r["exact_off"] and abs(e-v)<=a+1e-12
            and a<=e+v+1e-12 and abs(r["off"]-r["exact_off"])<=a+1e-12,key)
    if m=="scaled":
        return
    info = r["info"]
    rule = info["proposal" if m=="direct" else "rule"]
    support = _rule(rule,key)
    cols = r["fields"]
    require(len(cols)==len(set(cols))==14 and min(cols)>=0 and max(cols)<24,key)
    experts = set(support[0][-2:])==set(cols[4:6])
    require(experts==r["experts"] and r["found"]==(experts and
            set(support[0][:-2])==set(cols[:4])),(key,"support"))
    if m=="direct":
        norm,n = info["norm"],info["disagree"]
        require(0<=norm<=n+1e-10 and n<=1024 and abs(info["statistic"])<=norm+1e-10,key)
        close(info["threshold"],sqrt(2*log(100.)*norm))
        require(info["passed"]==(norm>0 and info["statistic"]>info["threshold"])
                and info["selected"]==r["kept"],key)
        if r["kept"]:
            require(info["passed"] and _rule(info["refit"],key)==support and
                    any(n==1 and w==r["weight"] for n,w in zip(r["rounds"],r["weights"])),key)
        else:
            require(r["weight"]==0 and all(r[k]==base[k] for k in base.keys()-{"cpu","model"}),key)
        return
    allowed = {"next","pair","switch","contrast"} if m=="all" else {"next",m}
    require(_rule(info["refit"],key)==support and r["weight"]==r["weights"][1] and
            all(a==b for i,(a,b) in enumerate(zip(r["rounds"],base["rounds"])) if i!=1),key)
    seq = info["sequence"]
    require(len(seq)==r["rounds"][1] and len(seq)<=len(info["inner"])<=128
            and set(seq+info["inner"])<=allowed and
            all(seq.count(k)==r[k] for k in ("next","pair","switch","contrast")),key)


def check228():
    cfg = _protocol(228)
    require(cfg["models"]==list(MODELS) and cfg["seeds"]==list(SEEDS)
            and cfg["primary"]=="mixed" and cfg["order"]==list(CASES)
            and cfg["comparisons"]==list(MODELS[1:-1]) and cfg["metrics"]==["risk","error"]
            and [cfg[k] for k in ("cap","width","n","test","valid")]==[128,24,5120,4096,1024],
            "228 design")
    old._games("silent")
    records = {}
    for (s,t,m),r in zip(product(SEEDS,CASES,MODELS),archive(228,256),strict=True):
        require((r["case"],r["seed"],r["model"])==(t,s,m),(t,s,m))
        records[t,s,m] = r
    for k in ("game","data"):
        require(len({r[k] for r in records.values()})==32,("228",k,"distinct games"))
    for t in CASES:
        values = bytes(x for s in SEEDS for x in records[t,s,"all"]["fields"])
        require(sha256(values).hexdigest()==FIXTURE,(t,"generator columns"))
        for s in SEEDS:
            base = records[t,s,"scaled"]
            info = records[t,s,"all"]["info"]
            require(0<base["bayes"]<log(2.),(t,s,"entropy"))
            for m in MODELS:
                key = (t,s,m)
                r = records[key]
                require(all(base[k]==r[k] for k in ("data","game","bayes","noise","zero")),key)
                if m in old.LIBS:
                    old._fit(r,key)
                else:
                    own(r,key,base)
                    if m!="scaled":
                        other = r["info"]
                        require(r["fields"]==records[t,s,"all"]["fields"] and
                                other.get("proposal",other.get("rule"))==info["rule"] and
                                ("refit" not in other or other["refit"]==info["refit"]),key)
    means = []
    for t,m in product(CASES,MODELS):
        items = [records[t,s,m] for s in SEEDS]
        means.append(dict(case=t,model=m,**{k:mean(r[k] for r in items) if k in items[0] else None
                                            for k in FIELDS}))
    _csv(228,"means","case model",means)
    intervals,upper = [],[]
    critical = student(15,1.-.025/12)
    for t,k,m in product(CASES,("risk","error"),MODELS[1:]):
        d = [records[t,s,"all"][k]-records[t,s,m][k] for s in SEEDS]
        delta,h = mean(d),critical*stdev(d)/4
        intervals.append(dict(case=t,metric=k,rival=m,delta=delta,low=delta-h,high=delta+h,
                              wins=sum(x< -1e-12 for x in d),losses=sum(x>1e-12 for x in d)))
        if t=="mixed" and m!="switch":
            upper.append(delta+h)
    _csv(228,"effects","case metric rival",intervals)
    require(len(upper)==12,"228 comparisons")
    print("228 verified 256 fits, 32 games and 28 contrasts.")
    print("228 mixed negative upper bounds",sum(x<0 for x in upper),"of 12, maximum",max(upper))


if __name__=="__main__":
    check228()
