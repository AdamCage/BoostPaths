"""Audit 229 without a network connection or scientific Python packages."""
from hashlib import sha256
from itertools import product
import json
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.confirm143.check_scale import _protocol
from research.confirm143.check_bench import _csv
from research.conditional219 import check as controls
from research.joint115.verify import RESULTS, archive, close, require, student
from research.peel229.covariance import check_covariance
from research.peel229.population import check_population
from research.peel229.report import render
from research.switch222.check import _rule
from research.suite169.check import _hashes

MANIFEST = RESULTS/"229/manifest.json"
CASES = ("dominant","mixed","twins")
MODELS = ("residual","exclude","original","scaled","catboost","lightgbm","xgboost")
SEEDS = tuple(range(229011,229035))
FIELDS = ("risk","observed","error","bayes","noise","exact","off","experts","found",
          "selector","weight","peeled","next","pair","switch","contrast","cpu")
ACTIONS = ("next","pair","switch","contrast")


def check_screen(r,base,key):
    t,s,m = key
    info = r["screen"]
    if m=="original":
        require(info is None and r["peeled"] is None,key)
        return
    other = base["info"]["rule"]
    first,second = info["first"],info["second"]
    require(0<second<=first<=4096 and info["top"]==other["left"] and info["runner"]==other["right"],
            (key,"initial ranking"))
    changed = first>4*second
    require(r["peeled"]==int(changed) and
            info["removed"]==(info["top"]["column"] if changed else None),key)
    if changed:
        rule = r["info"]["rule"]
        require(info["removed"] not in _rule(rule,key)[0],(key,"removed field"))
        if m=="residual":
            lo,hi = info["means"]
            require(-1<=lo<hi<=1,(key,"fitted sign means"))
    else:
        require(all(r[k]==base[k] for k in base.keys()-{"cpu","model","screen","peeled"}),
                (key,"unchanged screen"))
    if not changed or m=="exclude":
        require(info["means"] is None,key)


def check_synth(rows):
    cfg = _protocol(229)
    require(sha256((RESULTS/"229/protocol.json").read_bytes()).hexdigest()==
            "ea1310703f2417f30741ea03a6c8fd75ae0b35f096ba03c030d7ad77b53f48e1","229 launch")
    require(cfg["models"]==list(MODELS) and cfg["seeds"]==list(SEEDS)
            and cfg["order"]==list(CASES) and cfg["primary"]=="dominant" and cfg["step"]==10
            and cfg["metrics"]==["risk","error"] and cfg["comparisons"]==list(MODELS[2:])
            and [cfg[k] for k in ("n","test","valid","cap","width")]==[5120,4096,1024,128,24],
            "229 design")
    design = json.loads((RESULTS/"229/design.json").read_bytes())
    require(set(design)==set(map(str,SEEDS)),"generator coverage")
    records = {}
    for (s,t,m),r in zip(product(SEEDS,CASES,MODELS),rows,strict=True):
        key = t,s,m
        require(key==(r["case"],r["seed"],r["model"]),key)
        records[key] = r
    for field in ("data","game"):
        require(len({r[field] for r in rows})==72,(field,"coverage"))
    for s,t in product(SEEDS,CASES):
        fixture = design[str(s)]
        cols = fixture["columns"]
        require(len(set(cols))==len(cols)==14 and min(cols)>=0 and max(cols)<24,s)
        orig,base = records[t,s,"original"],records[t,s,"scaled"]
        require(base["data"]==fixture[t]["data"],(s,t,"input hash"))
        close(base["bayes"],fixture[t]["bayes"])
        for m in MODELS:
            key = t,s,m
            r = records[key]
            require(all(base[k]==r[k] for k in ("data","game","bayes","noise","zero")),key)
            if m in controls.LIBS:
                controls._fit(r,key)
                continue
            _hashes(r," ".join(controls.DIGESTS),key)
            require(r["stages"]==[] and len(r["weights"])==len(r["rounds"])==6 and
                    all(type(n) is int and 1<=n<=128 for n in r["rounds"]) and
                    all(0<=w<=1 for w in r["weights"]) and abs(sum(r["weights"])-1)<1e-12,key)
            require(all(isfinite(r[k]) and r[k]>=0 for k in controls.FIELDS+controls.EXACT),key)
            close(r["risk"]-r["bayes"],r["excess"])
            e,v,a = r["error"],r["exact"],r["approximation"]
            require(e+1e-12>=r["off"] and v+1e-12>=r["exact_off"] and abs(e-v)<=a+1e-12
                    and a<=e+v+1e-12 and abs(r["off"]-r["exact_off"])<=a+1e-12,key)
            if m=="scaled":
                continue
            check_screen(r,orig,key)
            trace = r["info"]
            support = _rule(trace["rule"],key)
            require(r["fields"]==cols and support==_rule(trace["refit"],key),key)
            experts = set(support[0][-2:])==set(cols[4:6])
            selector = set(support[0][:-2])==set(cols[:4])
            require(experts==r["experts"] and selector==r["selector"]
                    and r["found"]==(experts and selector),(key,"recovery"))
            seq,inner = trace["sequence"],trace["inner"]
            require(set(seq+inner)<=set(ACTIONS) and len(seq)==r["rounds"][1] and
                    len(seq)<=len(inner)<=128 and all(r[k]==seq.count(k) for k in ACTIONS)
                    and r["weight"]==r["weights"][1] and
                    all(r["rounds"][j]==base["rounds"][j] for j in (0,2,3,4,5)),key)
        for k in ("top","runner","first","second","removed"):
            require(records[t,s,"residual"]["screen"][k]==records[t,s,"exclude"]["screen"][k],(s,t,k))
    means = []
    for t,m in product(CASES,MODELS):
        items = [records[t,s,m] for s in SEEDS]
        means.append(dict(case=t,model=m,**{k:mean(r[k] for r in items) if items[0].get(k) is not None
                                            else None for k in FIELDS}))
    _csv(229,"means","case model",means)
    intervals,upper,ablation = [],[],[]
    critical = student(23,1.-.025/12)
    for t,k,m in product(CASES,("risk","error"),MODELS[1:]):
        d = [records[t,s,"residual"][k]-records[t,s,m][k] for s in SEEDS]
        delta,h = mean(d),critical*stdev(d)/sqrt(len(d))
        intervals.append(dict(case=t,metric=k,rival=m,delta=delta,low=delta-h,high=delta+h,
                              wins=sum(x< -1.e-12 for x in d),losses=sum(x>1.e-12 for x in d)))
        if t=="dominant":
            (ablation if m=="exclude" else upper).append(delta+h)
    _csv(229,"effects","case metric rival",intervals)
    require(len(upper)==10 and len(ablation)==2,"229 comparisons")
    print("229 verified 504 synthetic fits, 72 paired games, 21 means and 36 contrasts.")
    print("229 negative upper bounds",sum(x<0 for x in upper),"of 10, maximum",max(upper))
    print("229 vs exclusion only",sum(x<0 for x in ablation),"of 2, upper bounds",ablation)


def hashes():
    paths = {RESULTS/"228/manifest.json",ROOT/"research/229.md"}
    paths.update((ROOT/"src/boostpaths/peel_paths").glob("*.py"))
    paths.update((ROOT/"tests").glob("test_*229*.py"))
    paths.update(p for p in (ROOT/"research/peel229").iterdir()
                 if p.is_file() and p.suffix in (".py",".md",".html"))
    paths.update(p for p in MANIFEST.parent.iterdir() if p.is_file() and p!=MANIFEST)
    out = {}
    for p in sorted(paths):
        b = p.read_bytes()
        if p.suffix in (".md",".py",".jsonl",".html"):
            b = b.replace(b"\r\n",b"\n")
        out[p.relative_to(ROOT).as_posix()] = sha256(b).hexdigest()
    return out


def verify(seal=False):
    from research.peel229.real_check import check_real
    sums = hashes()
    rows = archive(229,720)
    check_population()
    check_covariance()
    check_synth(rows[216:])
    check_real(rows[:216])
    require(render()==(MANIFEST.parent/"Residual.html").read_bytes().replace(b"\r\n",b"\n"),"229 report")
    if seal:
        with MANIFEST.open("x",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(sums,indent=2,sort_keys=True)+"\n")
    require(sums==hashes()==json.loads(MANIFEST.read_bytes()),"229 manifest")
    print("229 verified",len(sums),"file hashes.")


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--seal"]),"229 arguments")
    verify(sys.argv[1:]==["--seal"])
