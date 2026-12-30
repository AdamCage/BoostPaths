"""Clock accounting for 246. This module has no numerical dependencies."""
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"results/246"
CACHE = ROOT/"outputs/capped246"
PLAN = OUT/"protocol.json"
TRIALS = OUT/"search.jsonl"
LOCK = OUT/"decisions.json"
FITS = OUT/"evaluations.jsonl"
TASKS = ("mot","fanrpm","metropt","pgcb","i94flow","ndvi","ijcnn1","svmguide1","nba","txhousing","clarklake")
LIBS = ("catboost","lightgbm","xgboost")
MODES = ("flat","jump",*LIBS)
POLICIES = (*MODES,*(m+"_global" for m in MODES),"relay")
SEED = 246011
N = 12
CAP = 1536


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def encode(value):
    return (json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def save(path,data):
    if path.exists():
        require(path.read_bytes()==data,"Would replace existing file "+str(path))
    else:
        with path.open("xb") as f:
            f.write(data)


def hash_file(path):
    data = (ROOT/path).read_bytes()
    if Path(path).suffix in (".py",".md",".html",".jsonl"):
        data = data.replace(b"\r\n",b"\n")
    return sha256(data).hexdigest()


def read(path):
    rows = {}
    for line in path.read_bytes().splitlines():
        r = json.loads(line)
        k = tuple(r["key"])
        require(k not in rows,"Repeated entry")
        rows[k] = r
    return rows


def mode(policy):
    require(policy in POLICIES,"Unknown procedure")
    return "flat" if policy=="relay" else policy.split("_")[0]


def kind(policy):
    return "relay" if policy=="relay" else "global" if "_" in policy else "raw"


def keys():
    return [(t,m,i) for t in TASKS for m in MODES for i in range(N)]


def path_hash(curve):
    return sha256(struct.pack("<%dd"%len(curve),*curve)).hexdigest()


def validate(r,plan,pair=True):
    t,m,i = r["key"]
    require(m in MODES and t in TASKS and type(i) is int and 0<=i<N,"Unexpected trial")
    require(r["params"]==plan["grid"][t][m][i],"Parameters")
    a = r["curve"]
    require(0<len(a)<=CAP and all(isfinite(x) and x>=0. for x in a),"Validation curve")
    j = 0
    for pos,x in enumerate(a):
        if x<a[j]:
            j = pos
        require(pos-j<50 or pos+1==len(a),"Ran past patience")
    require(len(a)==min(CAP,j+51) and r["rounds"]==j+1 and r["best"]==a[j],"Stopping")
    require(0<r["kept"]<=j+1 and (m=="lightgbm" or r["kept"]==j+1),"Incorrect prefix")
    require(path_hash(a)==r["hash"] and abs(r["checked"]-a[j])<2.e-5,"Validation agreement")
    require(set(r["cal"])==({"global","relay"} if m=="flat" else {"global"}),"Missing calibration")
    for k,item in r["cal"].items():
        require(len(item["theta"])==(4 if k=="relay" else 2) and
                all(isfinite(q) for q in item["theta"]) and 0<=item["gap"]<5e-12
                and 0<=item["cost"]<=item["prior"]+1.e-7 and item["error"]<1.e-8
                and abs(item["prior"]/plan["meta"][t]["n"][1]-r["checked"])<1.e-9,
                "Invalid calibration")
    require(len(r["clock"])==(2 if pair else 1),"Incorrect number of replicates")
    for c in r["clock"]:
        require(set(c)=={"raw",*r["cal"]} and all(type(q) is int and q>=0 for q in c.values()),
                "Invalid CPU measurement")


def schedule(group,policy):
    """Available incumbent and CPU after each completed proposal in order."""
    track = []
    cost = [0,0]
    best = None
    k = kind(policy)
    for i,r in enumerate(group):
        require(r["key"][1:]==[mode(policy),i],"Out of order")
        changed = best is None or r["best"]<group[best]["best"]
        if changed:
            best = i
        for j,c in enumerate(r["clock"]):
            cost[j] += c["raw"]+(c[k] if k!="raw" and changed else 0)
        track.append(dict(used=i+1,winner=best,both=max(cost),one=cost[0],two=cost[1]))
    return track


def pick(track,budget,clock="both"):
    """Right-continuous. A completed trial at exactly the limit is usable."""
    p = next((e for e in reversed(track) if e[clock]<=budget),None)
    require(p is not None,"No completed candidate")
    return p


def panel(rows,task):
    paths = {m:[rows[task,m,i] for i in range(N)] for m in MODES}
    lines = {p:schedule(paths[mode(p)],p) for p in POLICIES}
    low,cap = (max(line[j]["both"] for line in lines.values()) for j in (0,2))
    require(cap>=low>0,"Clock resolution insufficient")
    decisions = {}
    for name,line in lines.items():
        cuts = {"matched":pick(line,cap),"three":line[2],"twelve":line[-1],
                "one":pick(line,cap,"one"),"two":pick(line,cap,"two")}
        decisions[name] = dict(line=line,choices={k:p["used"] for k,p in cuts.items()})
    return dict(start=low,cap=cap,policies=decisions)


def decisions(rows):
    return {t:panel(rows,t) for t in TASKS}


def jobs(d):
    # All incumbents allow exact comparisons at any common budget or trial count.
    return sorted({(t,mode(p),e["winner"]) for t,a in d.items()
                   for p,r in a["policies"].items() for e in r["line"]})


def verify_search():
    plan = json.loads(PLAN.read_bytes())
    for name,digest in plan["files"].items():
        require(hash_file(name)==digest,"Changed file "+name)
    require((plan["tasks"],plan["modes"],plan["cap"],plan["seed"],plan["slots"])==
            (list(TASKS),list(MODES),CAP,SEED,N),"Unexpected protocol")
    rows = read(TRIALS)
    require(list(rows)==keys(),"Trial coverage")
    for r in rows.values():
        validate(r,plan)
    return rows
