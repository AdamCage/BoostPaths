"""Audit new outer fits and archived matches without loading any raw data."""
from math import isfinite, isclose, log
import json

from research.angle245 import decisions as d
from research.angle245.decisions import require, OWN, BRANCH, LIBS, FITS, OUT
from research.horizon244 import tables as games
from research.canopy243.check import _keys, _nat, _hex, _sorted, _triples, STATS


def structure(key,tree,meta,trial):
    t,s,m,slot = key
    _keys(tree,"structure_hash stats",key)
    a = tree["stats"]
    _keys(a," ".join(STATS)+" below roots continued"+(
        " price gain norm" if m in BRANCH else ""),key)
    require(_hex(tree["structure_hash"]) and all(_nat(a[k]) for k in STATS[:-1]) and
            all(_nat(a[k]) for k in ("below","roots","continued"))
            and isfinite(a["margin"]),key,"Tree counters")
    joint = a["corner"]+a["xor"]
    total = joint+a["axis"]
    depth,n = trial["params"]["max_depth"],trial["rounds"]
    require(joint==a["below"]+a["roots"] and a["roots"]<=n
            and total<=n*(2**depth-1) and a["below"]<=n*(2**depth-2)
            and a["continued"]<=min(joint,total-a["roots"],n*(2**(depth-1)-1))
            and joint-a["continued"]<=n*2**(depth-1)
            and (m not in ("axis","jump") or joint==0),key,"Invalid topology")
    require(16*total<=a["anchor_rows"]<=a["offered"]//2
            and a["offered"]<=meta["n_train"]*n*depth
            and 16*joint<=a["rebuild"]<=a["offered"]//2-16*a["axis"]
            and a["edits"]<=a["rebuild"] and (not total or a["offered"]>=meta["n_train"])
            and (a["margin"]>0 if joint else a["margin"]==a["rebuild"]==0),key,"Histograms")
    if m in BRANCH:
        full = joint*2*log(5*max(1,meta["features"]-1))
        require(all(0<=a[k] and isfinite(a[k]) for k in ("price","gain","norm"))
                and a["gain"]+1.e-10>=a["margin"]
                and a["price"]<=full*(1.+1.e-10)
                and (m!="flat" or isclose(a["price"],full,rel_tol=1.e-10))
                and (m not in ("jump","open") or a["price"]==0),key,"Prices")


def validate(key,r,meta,trial):
    t,s,m,slot = key
    own = m in OWN
    _keys(r,"key ns game scores tree rounds",key)
    require(tuple(r["key"])==key and r["rounds"]==trial["rounds"],key,"Changed refit")
    ns,p,g = r["ns"],r["scores"],r["game"]
    _keys(ns,"refit_ns predict_ns explain_ns game_ns"+(" exact_ns" if own else ""),key)
    # A short refit may be faster than one process clock tick on Windows.
    require(all(_nat(z) for z in ns.values()),key,"CPU")
    _keys(p,"logloss auc brier pred_hash attribution",key)
    pairs = 2*meta["test_positive"]*(meta["n_test"]-meta["test_positive"])
    require(_hex(p["pred_hash"]) and all(type(p[k]) is float and isfinite(p[k])
            for k in ("logloss","auc","brier")) and 0<=p["auc"]<=1 and 0<=p["brier"]<=1
            and p["brier"]<=p["logloss"]+1.e-12 and p["logloss"]<=35.
            and abs(p["auc"]*pairs-round(p["auc"]*pairs))<=1.e-6+2.e-15*pairs,key,"Scores")
    a = p["attribution"]
    _keys(a,"size_sum active top half_hits mask_points hash design error"+
          (" native_size native_hash native_error native_top" if own else ""),key)
    groups = meta["groups"]
    _triples(key,a["top"],groups)
    require(_hex(a["hash"]) and _hex(a["design"]) and 0<=a["error"]<=1.e-8
            and all(_nat(a[k]) for k in ("active","half_hits","size_sum","mask_points"))
            and sum(bool(u[0]) for u in a["top"])<=a["active"]<=32
            and a["active"]+groups*(32-a["active"])<=a["size_sum"]<=32*groups
            and a["mask_points"]<=4096 and a["half_hits"]<=96,key,"Permutation scores")
    games.validate_game(dict(task=t,seed=s,model=m,meta=meta,**p),g)
    if own:
        structure(key,r["tree"],meta,trial)
        require(0<=a["native_error"]<=1.e-8 and (g["hash"],g["size_sum"],g["top"])==
                (a["native_hash"],a["native_size"],a["native_top"]),key,"Exact explanation")
    else:
        require(r["tree"]=={},key,"Library fit")


def metadata(old):
    result = {(t,s):old[t,s,"canopy"]["meta"] for t,s in d.CASES}
    for r in json.loads((OUT/"transfer.json").read_bytes())["meta"]:
        result[r["task"],r["seed"]] = r
    return result


def shared(key,r,g):
    own = key[2] in OWN
    clock = {k:v for k,v in r["cpu"].items() if k not in ("search_ns","full_ns")}
    tree = {k:r["details"][k] for k in ("stats","structure_hash")} if own else {}
    return dict(key=list(key),game=g,ns=dict(**clock,game_ns=0),tree=tree,
                scores={k:r[k] for k in d.prev.SCORES},rounds=r["details"]["rounds"][0])


def read():
    old,exact,pool,available,picks = d.prepare()
    lock = d.make_lock(pool,available,picks)
    d.verify(lock)
    meta = metadata(old)
    keys = [tuple(z["key"]) for z in lock["refits"] if z["origin"]==245]
    fits = {}
    for key,line in zip(keys,FITS.read_bytes().splitlines(),strict=True):
        r = json.loads(line,object_pairs_hook=_sorted)
        require(d.encode(r)==line+b"\n",key,"JSON representation")
        fits[key] = r
    designs,models,predicted = {},{},{}
    for k in d.required(picks):
        if k in available:
            fits[k] = shared(k,available[k],exact[k[:3]])
        r,z,trial = fits[k],meta[k[:2]],pool[k]["trial"]
        validate(k,r,z,trial)
        base = z["data_hash"]
        g,p = r["game"],r["scores"]
        require(designs.setdefault(base,g["design"])==g["design"],k,"Reference sample changed")
        scores = tuple(p[f] for f in ("logloss","auc","brier"))
        require(predicted.setdefault((base,p["pred_hash"]),scores)==scores,k,"Identical predictions")
        signature = base,k[2],d.encode(trial["params"]),trial["rounds"]
        values = r["tree"],p,{a:b for a,b in g.items() if a!="seed"}
        require(models.setdefault(signature,values)==values,k,"Identical full training")
    return old,pool,available,picks,fits,meta
