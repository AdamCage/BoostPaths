"""Reconstruct choices, reachable budget states and measurement invariants."""
from fractions import Fraction
from research.guarded247.records import check_game
from research.common250 import ledger as l,budget
from research.common250.ledger import require,finite,digest,integer


def files():
    paths = ["results/250/protocol.json","results/250/validation.jsonl",
             "src/boostpaths/common_paths/path.py","research/common250/checks.md","research/horizon244/trees.py",
             "src/boostpaths/capped_paths/joint.py","src/boostpaths/guarded_paths/rank.py",
             *(f"research/guarded247/{f}.py" for f in ("records","audit","groups")),
             *(f"research/common250/{f}.py" for f in ("run","records","audit","prices","sensitivity"))]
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
    expected = {"train","predict"} if m==l.IF else {"train","predict","explain"}
    require(set(clock)=={"train","predict","explain"} and all(
            len(z)==len(ids) and all(integer(v,0,10**16) for v in z) for z in (clock[name] for name in expected)) and (m!=l.IF or clock["explain"]==[]),"CPU")
    for item in row["entries"]:
        path = trial["paths"][item["index"]]
        v = item["score"]
        require(item["valid"]==path["digest"] and finite(v["loss"]) and v["loss"]>=0 and
                finite(v["auc"]) and 0<=v["auc"]<=1 and finite(v["brier"]) and 0<=v["brier"]<=1
                and digest(v["digest"]),"Prediction scores")
        if m==l.IF:
            require(set(item)=={"index","valid","score"},"Unexpected forest fields")
            continue
        require(("price" in item)==(m=="template"),"Price coverage")
        if m=="template":
            check_path(item["price"],info["width"])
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
        require(r["used"]==r["nodes"] and r["actual"]==r["pairs"] and
                r["nodes"]<=r["parents"]<=limit and digest(r["levels"])
                and 0<=r["mixed"]<=r["offers"]<=r["level_count"]<=path["kept"]*d
                and 0<=r["multiple"]<=r["offers"]<=r["nodes"] and
                0<=r["pair_changes"]+r["partner_only"]<=r["modified"]<=r["edits"]<=2*r["modified"]
                and r["modified"]<=r["used"] and 0<=r["changed_levels"]<=r["offers"] and
                0<=r["first_xor"]<=min(path["kept"],r["xor"])
                and 0<=r["best"]<=r["selected"]+1.e-6 and r["scratch"]>0
                and abs(r["gain"]-r["selected"])<1.e-6*(1.+abs(r["gain"])),"Level objective")
        if m=="shared":
            require(r["pairs"]==0 and r["best"]==r["selected"],"Unexpected interaction")
        if m not in ("template","free"):
            require(r["modified"]==0,"Unexpected local edit")
        if m in ("common","corners","parity"):
            require(r["mixed"]==0,"Two rules on one level")
        if m=="corners":
            require(r["xor"]==0,"Unexpected XOR")
        if m=="parity":
            require(r["pairs"]==r["xor"],"Unexpected corner")


def check_path(row,width):
    m = row["parents"]
    points = row["segments"]
    require(integer(row["depth"],0,4) and integer(m,1,2**row["depth"]) and
            1<=len(points)<=2*m+1 and points[0]["start"]=="0" and points[-1]["edits"]==0 and
            integer(row["edits"],0,2*m) and integer(row["anchor"][0],0,width-1)
            and finite(row["axis"]) and finite(row["deployed"]),"Price design")
    previous = None
    for v in points:
        a,b,k = Fraction(v["start"]),Fraction(v["score"]),v["edits"]
        require(integer(k,0,2*m) and b>=Fraction(row["axis"]) and v["mask"] in (1,2,4,8,6,12),
                "Price state")
        if v["mask"]==12:
            require(v["partner"] is None and not k and b==Fraction(row["axis"]),"Outside score")
        else:
            j,u = v["partner"]
            require(integer(j,0,width-1) and integer(u,0,126) and j!=row["anchor"][0],"Partner")
        if previous is not None:
            c,d,r = previous
            require(c<a and k<r and d-r*a==b-k*a,"Price transition")
        previous = a,b,k
    expected = max(Fraction(v["score"])-2*v["edits"] for v in points)
    require(abs(float(expected)-row["deployed"])<=1.e-7*(1.+abs(row["deployed"])),"Edit objective")


def verify():
    doc,rows = verify_lock()
    fits = l.read(l.FITS)
    require(list(fits)==l.keys(doc),"Missing evaluation")
    designs = {}
    for k,row in fits.items():
        validate(row,doc,rows)
        if k[2]==l.IF:
            continue
        for item in row["entries"]:
            h = item["display"]["design"]
            require(designs.setdefault(k[:2],h)==h,"Different query or reference")
    return doc,rows,fits
