"""Descriptive categorical control. Rebuild the summary from the two raw ledgers."""
import csv
import io
from pathlib import Path
import sys
from itertools import product
from statistics import mean

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from research.ratio188.verify import (_protocol,_csv,RESULTS,archive,require,
                                       contrast,pooled,suite,validate)

OUT = RESULTS/"196"
FIELDS = ("logloss","auc","brier","fraction90","top3","mask_win","cpu")


def calculate():
    cfg,wide = _protocol(196),_protocol(194)
    coded,seeds = cfg["order"],cfg["seeds"]
    tasks = wide["order"]
    require(len(set(coded))==len(coded)==12 and set(coded)<=set(tasks) and
            seeds==wide["seeds"]==[194011,194014],"196 panel")
    previous = {(r["task"],r["seed"],r["model"]):r for r in archive(194,240)}
    native = {}
    for key,r in zip(product(coded,seeds),archive(196,24),strict=True):
        t,s = key
        validate(r,(t,s,"catboost"))
        ref = previous[t,s,"catboost"]
        keys = ("data_hash","split_hash","groups_hash","training_hash","design_hash","slack",
                "n_test","n_train","n_valid","n_inner","retained","groups","features")
        require(all(r[k]==ref[k] for k in keys),(t,s,"196 sample"))
        blocks = cfg["blocks"][t]
        cols = [i for b in blocks for i in b]
        require(len(cols)==len(set(cols)) and set(cols)<=set(range(r["features"])) and
                0<len(blocks)==r["categories"] and all(len(b)>=2 for b in blocks) and
                r["width"]==r["features"]-len(cols)+len(blocks),(t,s,"196 coding"))
        native[key] = r
    points = {}
    checks = []
    for t in tasks:
        for m in ("evidence","catboost"):
            points[t,m] = suite._pair(*(previous[t,s,m] for s in seeds))
        if t in coded:
            p = suite._pair(*(native[t,s] for s in seeds))
            p.update(model="native",categories=native[t,seeds[0]]["categories"],
                     width=native[t,seeds[0]]["width"])
            del p["explain"],p["predict"]
            checks.append(p)
            points[t,"native"] = p
        else:
            points[t,"native"] = points[t,"catboost"]
    _csv(196,"tasks","task model",checks)
    _csv(196,"means","model",[pooled(checks,model="native")])
    summary,effects = [],[]
    for name,panel in (("coded",coded),("all",tasks)):
        for m in ("evidence","catboost","native"):
            summary.append(dict(panel=name,model=m,tasks=len(panel),
                **{k:mean(points[t,m][k] for t in panel) for k in FIELDS}))
        effects.extend(contrast(points,panel,[("evidence","native"),("native","catboost")],name))
    return dict(paired=summary,effects=effects)


def verify(build=False):
    for name,rows in calculate().items():
        buf = io.StringIO(newline="")
        writer = csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        data = buf.getvalue().encode()
        path = OUT/(name+".csv")
        if build:
            with path.open("xb") as f:
                f.write(data)
        require(path.read_bytes()==data,("196",name))
    print("196 native control verified on 12 of 24 tasks.")


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--build"]),"Unknown arguments")
    verify(sys.argv[1:]==["--build"])
