"""Invariants and bookkeeping for experiment 247. Pure Python."""
from math import isfinite,isqrt
from pathlib import Path
import json
from research.capped246.ledger import require,encode,hash_file,save,read,path_hash,ROOT,MODES,LIBS,CAP

OUT = ROOT/"results/247"
CACHE = ROOT/"outputs/guarded247"
PLAN = OUT/"protocol.json"
TRIALS = OUT/"validation.jsonl"
LOCK = OUT/"decisions.json"
FITS = OUT/"evaluations.jsonl"
SEED = 247011
REPS = (0,1,2)
RULES = ("first","best","mean","stack","guard","free","double","hard")
DISPLAY = ("first","guard")


def digest(s):
    return type(s) is str and len(s)==64 and set(s)<=set("0123456789abcdef")


def finite(x):
    return type(x) in (float,int) and isfinite(x)


def integer(x,minval,maxval):
    return type(x) is int and minval<=x<=maxval


def plan():
    doc = json.loads(PLAN.read_bytes())
    for name,value in doc["files"].items():
        require(hash_file(name)==value,"Changed plan file "+name)
    require(doc["seed"]==SEED and doc["cap"]==CAP and doc["modes"]==list(MODES)
            and doc["rules"]==list(RULES) and list(doc["meta"])==list(doc["grid"]),
            "Wrong settings")
    history = set()
    for t,items in doc["meta"].items():
        require(len(items)==3 and len(doc["grid"][t])==3 and
                len({(i["groups"][0],i["groups"][1]) for i in items})==3,"Design length")
        for info in items:
            require(len(info["groups"])==len(info["n"])==len(info["positive"])==3
                    and all(digest(x) for x in [info["source"],*info["groups"]])
                    and all(n>=100 and integer(p,1,n-1)
                            for n,p in zip(info["n"],info["positive"]))
                    and info["width"]==len(info["groups_x"]) and len(set(info["groups_x"]))>=4
                    and set(info["groups_x"])==set(range(len(set(info["groups_x"]))))
                    and info["source"] not in history,"Design")
            history.add(info["source"])
    return doc


def keys(doc):
    return [(t,j,m) for t in sorted(doc["meta"]) for j in REPS for m in MODES]


def validate(row,doc):
    t,j,m = row["key"]
    parts = row["paths"]
    info = doc["meta"][t][j]
    n,y = info["n"][1],info["positive"][1]
    k = min(isqrt(n)//4,y,n-y)
    require(len(parts)==3 and row["k"]==k and digest(row["digest"]),"Search design")
    for p,want in zip(parts,doc["grid"][t][j][m],strict=True):
        curve = p["curve"]
        require(p["params"]==want and 1<=len(curve)<=CAP and
                all(finite(a) and a>=0. for a in curve),"Validation curve")
        stop = 0
        for ix,loss in enumerate(curve):
            if loss<curve[stop]:
                stop = ix
            require(ix-stop<50 or ix==len(curve)-1,"Past patience")
        require(len(curve)==min(CAP,stop+51) and p["rounds"]==stop+1 and
                p["hash"]==path_hash(curve) and p["best"]==curve[stop] and
                abs(p["best"]-p["checked"])<2.e-5 and digest(p["digest"]) and
                integer(p["kept"],1,stop+1) and (p["kept"]==stop+1 or m=="lightgbm"),"Prefix")
    require(set(row["pools"])==set(RULES),"Missing decision")
    best = min(range(3),key=lambda j:parts[j]["best"])
    prices = row["vertices"]
    require(len(prices)==3 and all(finite(x) for x in prices) and prices[0]==0.,"Vertices")
    fixed = {"first":[1.,0.,0.],"mean":[1/3]*3,"best":[float(j==best) for j in range(3)],
             "hard":[float(j==prices.index(min(prices))) for j in range(3)]}
    for rule,v in row["pools"].items():
        w = v["weights"]
        require(len(w)==3 and all(finite(x) and 0<=x<=1 for x in w)
                and abs(sum(w)-1.)<1.e-12 and
                all(finite(v[f]) for f in ("clean","worst","free","strong","cost"))
                and digest(v["digest"]),"Invalid pool")
        require(v["free"]+1.e-10>=v["worst"]>=v["clean"]-1.e-10
                and v["strong"]>=v["worst"]-1.e-10 and
                integer(v["edits"],0,2*k) and v["edits"]%2==0,"Invalid sensitivity")
        if rule in fixed:
            require(w==fixed[rule] and "lower" not in v and abs(v["cost"]-v["clean"])<1.e-12,
                    "Fixed coefficients")
        else:
            field = dict(guard="worst",free="free",double="strong",stack="clean")[rule]
            require(abs(v["cost"]-v[field])<1.e-10 and v["cost"]<=0. and
                    0<=v["cost"]-v["lower"]<=1.e-10 and integer(v["rays"],1,64),"Solver bound")
    p = row["pools"]
    require(p["first"]["clean"]==p["first"]["worst"]==0. and
            abs(p["hard"]["worst"]-min(prices))<1.e-10 and
            abs(p["best"]["worst"]-prices[best])<1.e-10,"Anchor comparison")
    for rule,metric in (("guard","worst"),("free","free"),("double","strong"),("stack","clean")):
        require(p[rule]["lower"]<=min(v[metric] for v in p.values())+1.e-10,"Dominated minimum")
    for c in row["clock"]:
        require(len(c["train"])==3 and set(c["pool"])=={"stack","guard","double","free"} and
                all(integer(v,0,10**16) for v in (*c["train"],*c["pool"].values())),
                "Clock values")


def verify_search():
    doc = plan()
    rows = read(TRIALS)
    require(list(rows)==keys(doc),"Coverage")
    for row in rows.values():
        validate(row,doc)
        require(len(row["clock"])==1,"Search clocks")
    return doc,rows
