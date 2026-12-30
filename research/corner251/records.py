"""Reconstruct choices, reachable budget states and measurement invariants."""
import json
from research.guarded247.records import check_game
from research.corner251 import ledger as l,budget
from research.corner251.ledger import require,finite,digest,integer


def files():
    paths = ["results/251/protocol.json","results/251/validation.jsonl",
             "research/corner251/checks.md","research/horizon244/trees.py",
             "src/boostpaths/capped_paths/joint.py","src/boostpaths/guarded_paths/rank.py",
             *(f"research/guarded247/{f}.py" for f in ("records","audit","groups")),
             *(f"research/corner251/{f}.py" for f in ("run","records","audit",))]
    return {p:l.hash_file(p) for p in paths}


def lock():
    doc,rows = l.verify_search()
    jobs = {t:[budget.plans({m:rows[t,j,m] for m in l.MODES}) for j in l.REPS]
            for t in doc["meta"]}
    return dict(files=files(),jobs=jobs,queries=32),doc,rows


def verify_lock():
    receipt,doc,rows = lock()
    require(l.encode(receipt)==l.LOCK.read_bytes(),"Unexpected assignment")
    return doc,rows


def validate(row,doc,rows,jobs):
    t,j,m = k = tuple(row["key"])
    trial = rows[k]
    info = doc["meta"][t][j]
    fields = len(set(info["groups_x"]))
    count = l.slots(m)
    require(len(row["clock"])==1 and [r["index"] for r in row["entries"]]==list(range(count)),"Trial coverage")
    clock = row["clock"][0]
    require(set(clock)=={"train","predict","explain"} and all(
            len(z)==count and all(integer(v,0,10**16) for v in z) for z in clock.values()),"CPU")
    def score(v):
        require(finite(v["loss"]) and v["loss"]>=0 and finite(v["auc"]) and 0<=v["auc"]<=1 and
                finite(v["brier"]) and 0<=v["brier"]<=1 and digest(v["digest"]),"Prediction scores")
    for item in row["entries"]:
        path = trial["paths"][item["index"]]
        score(item["score"])
        require(item["valid"]==path["digest"] and ("structure" in item)==(m not in l.LIBS),"Prefix or structure")
        if m in l.LIBS:
            continue
        r = item["structure"]
        d = path["params"]["max_depth"]
        limit = (2**d-1)*path["kept"]
        require(digest(r["digest"]) and integer(r["nodes"],0,limit) and
                integer(r["pairs"],0,r["nodes"]) and integer(r["continued"],0,r["pairs"]) and
                integer(r["xor"],0,r["pairs"] if m=="common" else 0),"Topology")
        require(r["used"]==r["nodes"] and r["actual"]==r["pairs"] and
                r["nodes"]<=r["parents"]<=limit and digest(r["levels"])
                and 0<=r["offers"]<=r["level_count"]<=path["kept"]*d
                and 0<=r["multiple"]<=r["offers"]<=r["nodes"]
                and 0<=r["best"]<=r["selected"]+1.e-6 and r["scratch"]>0
                and abs(r["gain"]-r["selected"])<1.e-6*(1.+abs(r["gain"])),"Level objective")
        if m=="shared":
            require(r["pairs"]==0 and r["best"]==r["selected"],"Unexpected interaction")
    choices = jobs[t][j]["choices"][m]
    require(row["results"].keys()==choices.keys(),"Rule coverage")
    for a,v in row["results"].items():
        w = choices[a]
        require(w==v["weights"] and all(z>=0 for z in w) and abs(sum(w)-1.)<1.e-10,"Decision")
        score(v["score"])
        check_game(m,v["display"],fields)
        target = sum(z*q["score"]["loss"] for z,q in zip(w,row["entries"]))
        require(v["score"]["loss"]<=target+1.e-10,"External Jensen bound")
        if 1. in w:
            require(v["score"]==row["entries"][w.index(1.)]["score"],"One winner")
    if m not in l.CORE:
        require(not row["law"] and not row["timing"],"Control fields")
        return
    require(set(row["timing"])=={"earlier","later"} and all(
            set(d)=={"best","vote"} and all(finite(z) and z>=0 for z in d.values())
            for d in row["timing"].values()),"Clock comparison")
    u = row["law"]
    values = u["radii"]
    require(len(values)==32 and all(r is None or finite(r) and 0<=r<=1 for r in values) and
            all(u[name]==sum(r is None or r>limit for r in values)
                for name,limit in zip(("nominal","half","all"),(0.,.5,1.))),"Law diagnostics")


def verify():
    doc,rows = verify_lock()
    fits = l.read(l.FITS)
    jobs = json.loads(l.LOCK.read_bytes())["jobs"]
    require(list(fits)==l.keys(doc),"Missing evaluation")
    designs = {}
    for k,row in fits.items():
        validate(row,doc,rows,jobs)
        t,j,m = k
        if m=="corner":
            a = row["entries"][0]
            b = fits[t,j,"old"]["entries"][0]
            require(a["score"]==b["score"] and a["valid"]==b["valid"]
                    and a["structure"]["digest"]==b["structure"]["digest"]
                    and a["structure"]["levels"]==b["structure"]["levels"]
                    and rows[k]["paths"][0]["hash"]==rows[t,j,"old"]["paths"][0]["hash"],
                    "Changed corner path")
        for item in row["results"].values():
            h = item["display"]["design"]
            require(designs.setdefault(k[:2],h)==h,"Different query or reference")
    return doc,rows,fits
