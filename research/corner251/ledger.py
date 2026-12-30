"""Standard-library checks of both selection and stopping for study 251."""
import json
from hashlib import sha256
from research.guarded247.ledger import (require,encode,hash_file,save,read,path_hash,ROOT,LIBS,
                                        CAP,REPS,digest,finite,integer)

OUT = ROOT/"results/251"
CACHE = ROOT/"outputs/corner251"
PLAN = OUT/"protocol.json"
TRIALS = OUT/"validation.jsonl"
LOCK = OUT/"decisions.json"
FITS = OUT/"evaluations.jsonl"
SEED = 251011
CORE = ("corner",*LIBS)
MODES = (*CORE,"common","shared","old","dry","legacy")
RULES = ("first","best","vote","matched","mean","three","full","threevote","fullvote","fourth","avgfull","boot")
SLOTS = 6
DRAWS = 512
FLOOR = 2


def slots(m):
    return SLOTS if m in CORE else 1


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
    require(doc['floor']==FLOOR and doc['slots']==SLOTS and all(
            len({s['groups'][2] for s in g})==1 for g in doc['meta'].values()),'Test roles or CPU settings')
    return doc


def keys(doc):
    return [(t,j,m) for t in sorted(doc["meta"]) for j in REPS for m in MODES]


def signature(parts):
    return sha256(encode([v["digest"] for v in parts])).hexdigest()


def validate(row,doc):
    t,j,m = row["key"]
    parts = row["paths"]
    count = slots(m)
    require(len(parts)==count and signature(parts)==row["digest"],"Search design")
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
    require(row["best"]==incumbent(row,count),"Incorrect final winner")
    votes = row["votes"]
    require(len(votes)==count,"Missing votes")
    n = doc["meta"][t][j]["n"][1]
    for k,item in enumerate(votes,1):
        a,b = item["weights"],item["losses"]
        require(len(a)==len(b)==k and all(finite(w) and 0<=w<=1 for w in a)
                and abs(sum(a)-1.)<1.e-10 and digest(item["digest"])
                and all(abs(v["checked"]-z)<1.e-9 for v,z in zip(parts,b))
                and integer(item["switches"],0,n*(k-1)),"Vote inputs")
        gap = sum(x*(y-min(b)) for x,y in zip(a,b))
        require(all(finite(item[f]) for f in ("regret","bound","validation"))
                and abs(item["regret"]-gap)<1.e-10 and gap<=item["bound"]+1.e-10
                and 0<=item["validation"]<=min(b)+gap+1.e-10,"Jensen or transfer bound")
    require(len(row["boot"])==count and all(len(v)==i and sum(v)==DRAWS
            and all(integer(w,0,DRAWS) for w in v) for i,v in enumerate(row["boot"],1)),
            "Bootstrap counts")
    require(len(row["clock"])==1,"Single timing pass")
    check_times(row["clock"][0],count)


def check_times(clock,count):
    require(set(clock)=={"train","vote","boot"} and integer(clock["boot"],0,10**16) and all(len(v)==count and
            all(integer(x,0,10**16) for x in v) for v in (clock['train'],clock['vote'])),"Clock data")


def incumbent(row,count):
    return min(range(count),key=lambda i:row["paths"][i]["best"])


def verify_search():
    doc = plan()
    rows = read(TRIALS)
    require(list(rows)==keys(doc),"Coverage")
    for row in rows.values():
        a,b = row["clock"]
        validate({**row,"clock":[a]},doc)
        check_times(b,len(row["paths"]))
    return doc,rows
