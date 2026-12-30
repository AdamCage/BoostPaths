"""Standard-library checks of both selection and stopping for study 248."""
import json
from research.guarded247.ledger import (require,encode,hash_file,save,read,path_hash,ROOT,LIBS,
                                        CAP,REPS,digest,finite,integer)

OUT = ROOT/"results/248"
CACHE = ROOT/"outputs/pooled248"
PLAN = OUT/"protocol.json"
TRIALS = OUT/"validation.jsonl"
LOCK = OUT/"decisions.json"
FITS = OUT/"evaluations.jsonl"
SEED = 248011
CORE = ("joint",*LIBS)
MODES = (*CORE,"pooled","axis","shared","uncoupled","unbounded","cheap","local","rigid","delayed","flat","jump")
RULES = ("first","best","mean","standard")
NEW = tuple(m for m in MODES if m not in (*LIBS,"flat","jump"))


def policies(m):
    return RULES if m in CORE else ("first",)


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
    count = 3 if m in CORE else 1
    require(len(parts)==count and digest(row["digest"]),"Search design")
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
    best = min(range(count),key=lambda j:parts[j]["best"])
    require(row["best"]==best and set(row["decisions"])==set(policies(m)),"Validation choice")
    for a,h in row["decisions"].items():
        require(digest(h),"Chosen forecast hash")
        if a!="mean":
            index = {"first":0,"standard":1,"best":best}[a]
            require(h==parts[index]["digest"],"Different forecast")
    times = row["clock"][0]["train"]
    require(len(row["clock"])==1 and len(times)==count and
            all(integer(v,0,10**16) for v in times),"Timing")


def verify_search():
    doc = plan()
    rows = read(TRIALS)
    require(list(rows)==keys(doc),"Coverage")
    for row in rows.values():
        validate(row,doc)
        require(len(row["clock"])==1,"Search clocks")
    return doc,rows
