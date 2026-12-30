"""Rebuild the assignment of test roles and check external coverage."""
import json
from research.guarded247 import ledger as l
from research.guarded247.ledger import require,finite,digest,integer


def files():
    paths = ["results/247/protocol.json","results/247/validation.jsonl",
             "src/boostpaths/guarded_paths/rank.py","src/boostpaths/capped_paths/joint.py",
             "src/boostpaths/capped_paths/certificate.py","research/horizon244/trees.py",
             "research/guarded247/checks.md",
             *(f"research/guarded247/{f}.py" for f in ("run","records","audit","groups"))]
    return {p:l.hash_file(p) for p in paths}


def lock():
    doc,rows = l.verify_search()
    jobs = [dict(key=r["key"],valid=r["digest"],
                 weights={m:r["pools"][m]["weights"] for m in l.RULES})
            for r in rows.values()]
    return dict(files=files(),jobs=jobs,display=l.DISPLAY,queries=32,profile=8),doc,rows


def verify_lock():
    receipt,doc,rows = lock()
    require(l.encode(receipt)==l.LOCK.read_bytes(),"Unexpected assignment")
    return doc,rows


def check_game(m,r,p):
    require(digest(r["design"]) and digest(r["digest"]) and digest(r["top"]),"Game hashes")
    require(integer(r["size"],32,32*p) and integer(r["active"],0,32)
            and integer(r["signed"],0,96) and integer(r["reserve"],r["signed"],96),
            "Explanation metrics")
    require(finite(r["error"]) and 0<=r["error"]<(5.e-4 if m=="xgboost" else 1.e-8),
            "Score reconstruction")
    for a,b in (("fixed10","fixed05"),("free10","free05"),
                ("free10","fixed10"),("free05","fixed05")):
        require(integer(r[a],0,32) and integer(r[b],r[a],32),"Reference nesting")


def check_joint(doc,guard,p):
    require(set(doc)=={"original","preserve","free"},"Wrong transfer regimes")
    for regime,rows in doc.items():
        require(len(rows)==8,"Missing boundary")
        for r in rows:
            unit = 6*(p-3)
            require(integer(r["contrasts"],unit,unit*65) and r["contrasts"]%unit==0 and
                    integer(r["crossing"],0,r["contrasts"]) and
                    integer(r["solved"],0,r["crossing"]),"Number of crossings")
            require(regime!="original" or unit==r["contrasts"],"Original references")
            if r["lo"] is None:
                require(r["hi"] is None and r["crossing"]==r["solved"]==0 and
                        "witness" not in r,"No failure")
                continue
            require(r["crossing"]>0 and finite(r["lo"]) and finite(r["hi"]) and
                    guard["lower"]-1.e-10<=r["lo"]<=r["hi"] and
                    r["hi"]-r["lo"]<1.e-9 and finite(r["gap"]) and r["gap"]<1.e-9 and
                    digest(r["witness"]) and 0<=r["transfer"]<=(0 if regime=="original" else .1)+1.e-12,
                    "Ranking interval")
    for a,b in (("original","preserve"),("preserve","free")):
        for i,j in zip(doc[a],doc[b],strict=True):
            if i["hi"] is not None:
                require(j["lo"] is not None and j["lo"]<=i["hi"]+1.e-9,"Failure set nesting")


def validate(row,doc,rows):
    t,j,m = k = tuple(row["key"])
    trial = rows[k]
    info = doc["meta"][t][j]
    fields = len(set(info["groups_x"]))
    require(row["valid"]==trial["digest"] and digest(row["components"]) and
            digest(row["outputs"]) and len(row["clock"])==1,"External identity")
    clock = row["clock"][0]
    require(len(clock["train"])==len(clock["predict"])==len(clock["explain"])==3
            and set(clock["pool"])=={"guard","double","free","stack"} and
            all(integer(z,0,10**16) for z in [*clock["train"],*clock["predict"],*clock["explain"],
                                               *clock["pool"].values(),clock["compile"]]),"CPU")
    require(set(row["scores"])==set(l.RULES) and set(row["display"])==set(l.DISPLAY),"Missing policies")
    seen = {}
    for rule,v in row["scores"].items():
        require(finite(v["loss"]) and v["loss"]>=0 and finite(v["auc"]) and
                0<=v["auc"]<=1 and finite(v["brier"]) and 0<=v["brier"]<=1 and
                digest(v["digest"]),"Prediction scores")
        w = tuple(trial["pools"][rule]["weights"])
        require(seen.setdefault(w,v)==v,"Contradictory identical predictions")
    for d in row["display"].values():
        check_game(m,d,fields)
    require(("topology" in row)==(m not in l.LIBS) and ("joint" in row)==(m=="flat"),
            "Unexpected measurements")
    if "topology" in row:
        require(set(row["topology"])==set(l.DISPLAY) and 0<=row["identity"]<1.e-8 and
                0<=row["attribution"]<1.e-8 and integer(clock["compiled_predict"],0,10**16)
                and integer(clock["compiled_explain"],0,10**16),"Compilation")
        for rule,r in row["topology"].items():
            limit = sum((2**path["params"]["max_depth"]-1)*path["kept"]
                        for path,w in zip(trial["paths"],trial["pools"][rule]["weights"],strict=True)
                        if w>0)
            require(digest(r["digest"]) and integer(r["nodes"],0,limit) and
                    integer(r["pairs"],0,r["nodes"]) and integer(r["continued"],0,r["pairs"]) and
                    integer(r["xor"],0,r["pairs"]) and (m=="flat" or r["pairs"]==0),"Topology")
    if "joint" in row:
        check_joint(row["joint"],trial["pools"]["guard"],fields)


def verify():
    doc,rows = verify_lock()
    fits = l.read(l.FITS)
    require(list(fits)==l.keys(doc),"Missing evaluation")
    designs = {}
    for k,row in fits.items():
        validate(row,doc,rows)
        for d in row["display"].values():
            require(designs.setdefault(k[:2],d["design"])==d["design"],"Different query or reference")
    return doc,rows,fits
