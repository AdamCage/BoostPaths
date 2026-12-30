"""Reconstruct choices, reachable budget states and measurement invariants."""
from research.guarded247.records import check_game
from research.shared249 import ledger as l,budget
from research.shared249.ledger import require,finite,digest,integer


def files():
    paths = ["results/249/protocol.json","results/249/validation.jsonl",
             "research/shared249/checks.md","research/horizon244/trees.py",
             "src/boostpaths/capped_paths/joint.py","src/boostpaths/guarded_paths/rank.py",
             *(f"research/guarded247/{f}.py" for f in ("records","audit","groups")),
             *(f"research/shared249/{f}.py" for f in ("run","records","audit","sensitivity"))]
    return {p:l.hash_file(p) for p in paths}


def lock():
    doc,rows = l.verify_search()
    jobs = {t:[budget.schedule({m:rows[t,j,m] for m in l.MODES}) for j in l.REPS]
            for t in doc["meta"]}
    return dict(files=files(),jobs=jobs,queries=32),doc,rows


def verify_lock():
    receipt,doc,rows = lock()
    require(l.encode(receipt)==l.LOCK.read_bytes(),"Unexpected assignment")
    return doc,rows


def validate(row,doc,rows):
    t,j,m = k = tuple(row["key"])
    trial = rows[k]
    info = doc["meta"][t][j]
    fields = len(set(info["groups_x"]))
    ids = sorted(set(l.incumbent(trial,i+1) for i in range(len(trial["paths"]))))
    require(len(row["clock"])==1 and [r["index"] for r in row["entries"]]==ids,"Incumbent coverage")
    clock = row["clock"][0]
    require(set(clock)=={"train","predict","explain"} and all(
            len(z)==len(ids) and all(integer(v,0,10**16) for v in z) for z in clock.values()),"CPU")
    for item in row["entries"]:
        path = trial["paths"][item["index"]]
        v = item["score"]
        require(item["valid"]==path["digest"] and finite(v["loss"]) and v["loss"]>=0 and
                finite(v["auc"]) and 0<=v["auc"]<=1 and finite(v["brier"]) and 0<=v["brier"]<=1
                and digest(v["digest"]),"Prediction scores")
        check_game(m,item["display"],fields)
        require(("structure" in item)==(m not in l.LIBS),"Expected topology")
        if m in l.LIBS:
            continue
        r = item["structure"]
        d = path["params"]["max_depth"]
        limit = (2**d-1)*path["kept"]
        require(digest(r["digest"]) and integer(r["nodes"],0,limit) and
                integer(r["pairs"],0,r["nodes"]) and integer(r["continued"],0,r["pairs"]) and
                integer(r["xor"],0,r["pairs"]),"Topology")
        if m=="joint":
            continue
        require(r["used"]==r["nodes"] and r["actual"]==r["pairs"] and
                r["nodes"]<=r["parents"]<=limit and digest(r["levels"])
                and 0<=r["mixed"]<=r["offers"]<=r["level_count"]<=path["kept"]*d
                and 0<=r["multiple"]<=r["offers"]<=r["pairs"] and
                0<=r["direct"]<=r["first_xor"]<=min(path["kept"],r["xor"])
                and 0<=r["best"]<=r["selected"]+1.e-6 and r["scratch"]>0
                and abs(r["gain"]-r["selected"])<1.e-6*(1.+abs(r["gain"])),"Level objective")
        if m in ("shared","untethered"):
            require(r["pairs"]==0 and r["best"]==r["selected"],"Unexpected interaction")
        if m!="scout":
            require(r["direct"]==0,"Unexpected free root XOR")
        if m=="common":
            require(r["mixed"]==0,"Two rules on one level")


def verify():
    doc,rows = verify_lock()
    fits = l.read(l.FITS)
    require(list(fits)==l.keys(doc),"Missing evaluation")
    designs = {}
    for k,row in fits.items():
        validate(row,doc,rows)
        for item in row["entries"]:
            h = item["display"]["design"]
            require(designs.setdefault(k[:2],h)==h,"Different query or reference")
    return doc,rows,fits
