"""Reproduce the 66 exposed common fits from 249 with the template search restricted to zero edits."""
from research.shared249 import records
from research.common250 import ledger as l
from research.common250.ledger import require

FILE = l.OUT/"identity.jsonl"


def verify():
    doc,rows,fits = records.verify()
    known = l.read(FILE)
    require(list(known)==[k for k in rows if k[2]=="common"],"Common coverage")
    for k,item in known.items():
        v = rows[k]["paths"][0]
        record = fits[k]["entries"][0]
        require(item["valid"]==v["digest"] and item["curve"]==v["hash"] and
                item["test"]==record["score"]["digest"] and
                item["tree"]==record["structure"]["digest"] and item["kept"]==v["kept"],
                "Common reimplementation mismatch")
    return known


def rebuild(pair):
    from research.shared249 import data
    from boostpaths.common_paths import TemplateBoost
    from research.guarded247.audit import structure
    (t,j,m),info = pair
    train,valid,test = (data.part(t,j,z,info) for z in range(3))
    clf = TemplateBoost(mode='common').fit(*train,eval_set=valid)
    print("Rebuilt",t,j,flush=True)
    return dict(key=[t,j,m],valid=data.digest(clf.decision_function(valid[0])),
                test=data.digest(clf.decision_function(test[0])),kept=clf.n_estimators_,
                curve=l.path_hash(clf.validation_curve_.tolist()),tree=structure(clf)["digest"])


def build():
    doc,rows,_ = records.verify()
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=10) as pool:
        out = list(pool.map(rebuild,[(k,doc["meta"][k[0]][k[1]]) for k in rows if k[2]=="common"]))
    l.OUT.mkdir(parents=True,exist_ok=True)
    l.save(FILE,b"".join(l.encode(r) for r in out))


if __name__=="__main__":
    import sys
    require(sys.argv[1:] in ([],["--replay"]),"Identity arguments")
    if len(sys.argv)>1:
        build()
    print("Verified",len(verify()),"identities")
