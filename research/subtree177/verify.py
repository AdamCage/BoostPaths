"""Audit 177–187 from journals and locked study definitions without ML dependencies."""
from hashlib import sha256
from itertools import product
import json
from math import sqrt, isfinite
from pathlib import Path
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.confirm143.check_bench import SIGNS, LIBS, _csv, _rank
from research.confirm143.check_scale import _protocol
from research.duo157.verify import weights
from research.field182 import check as field
from research.joint115.verify import RESULTS, archive, close, require, student
from research.suite169.check import _pair
from research.subtree177 import sensitivity


FOLDERS = ("subtree177", "medium178", "shrink179", "branches180", "lock181",
           "field182", "transfer183", "leaf184", "uniform185", "power186", "geometry187")
MODULES = ("subtree", "subtree_kernel", "regularized_subtree", "mixed_subtree", "leaf_mixture", "subtree_trace")
MANIFEST = RESULTS/"187/manifest.json"
ARMS = ("plain", "local", "nested", "half")
SMALL = (143011, 143014)
MEDIUM = (169011, 169014)
CONTRASTS = (("nested","plain"), ("nested","local"), ("half","nested"), ("half","plain"))


def hashes():
    files = {ROOT/f"src/boostpaths/{m}.py" for m in MODULES}
    files.add(RESULTS/"176/manifest.json")
    for n, folder in enumerate(FOLDERS, 177):
        files.add(ROOT/f"research/{n}.md")
        files.update(p for p in (ROOT/"research"/folder).iterdir() if p.suffix in (".md",".py"))
        files.update((ROOT/"tests").glob(f"test_*{n}*.py"))
        files.update(p for p in (RESULTS/str(n)).rglob("*") if p != MANIFEST and
                     p.suffix in (".json",".jsonl",".csv",".html",".gz"))
    result = {}
    for p in sorted(files):
        b = p.read_bytes()
        if p.suffix in (".py", ".md", ".html", ".jsonl"):
            b = b.replace(b"\r\n", b"\n")
        result[p.relative_to(ROOT).as_posix()] = sha256(b).hexdigest()
    return result


def pooled(rows, **ids):
    out = {}
    for k in rows[0].keys()-ids.keys()-{"task","model","outer"}:
        vals = [r[k] for r in rows if r[k] is not None]
        out[k] = mean(vals) if vals else None
    return dict(**out, **ids)


def contrast(points, order, pairs, tag):
    out = []
    for metric, direction in {"logloss": 1, **SIGNS}.items():
        pred = metric == "logloss"
        factor = student(len(order)-1, 1-(.025/3 if pred else .05/9))/sqrt(len(order))
        for a,b in pairs:
            d = [direction*(points[t,a][metric]-points[t,b][metric]) for t in order]
            gap = mean(d)
            width = factor*stdev(d)
            out.append(dict(panel=tag, metric=metric, model=a, rival=b,
                            delta=gap, low=gap-width if pred else None, high=gap+width,
                            passed=gap+width < (0. if pred else .03),
                            wins=sum(v < -1e-12 for v in d), losses=sum(v > 1e-12 for v in d)))
    return out


def small_tables(tag, records, models, comparisons):
    cfg = _protocol(tag)
    order = cfg["order"]
    seeds = MEDIUM if tag == 178 else SMALL
    require(len(order) == len(set(order)) == (14 if tag == 178 else 34)
            and tuple(cfg["seeds"]) == seeds, (tag,"panel"))
    points = {}
    for t, m in product(order, models):
        pair = [records[t, s, m] for s in seeds]
        for s, r in zip(seeds, pair):
            require((t, s, m) == (r["task"],r["seed"],r["model"])
                    and r["attribution"]["method"] == m and r["attribution"]["seed"] == s
                    and r["attribution"]["error"] < 1e-8 and r["attribution"]["group_error"] < 1e-8,
                    (tag,t,s,m,"identity or attribution"))
            for k, v in zip(weights(r["path_losses"], r.get("slack", .0005)), r["weights"], strict=True):
                close(k, v)
            require(len(r["gates"]) == len(r["weights"]) == 6 and
                    all(1 <= i <= j <= 768 for i,j in zip(r["rounds"], r["evaluated"], strict=True)) and
                    all(0 <= a <= c+1e-8 and 0 <= f <= c and isfinite(z) for c,a,f,z in r["gates"]),
                    (tag,t,s,m,"gates"))
        p = _pair(*pair)
        del p["explain"], p["predict"]
        gates = [g for r in pair for g in r["gates"]]
        total = sum(v[0] for v in gates)
        p.update(retention=sum(v[1] for v in gates)/total if total else None,
                 suppressed=sum(v[2] for v in gates)/total if total else None,
                 selected=mean(n for r in pair for n in r["rounds"]))
        points[t,m] = p
    _rank(points, order, models)
    _csv(tag, "tasks", "task model", list(points.values()))
    _csv(tag, "means", "model", [pooled([points[t,m] for t in order], model=m) for m in models])
    effects = contrast(points, order, comparisons, "medium" if tag == 178 else "small")
    _csv(tag, "effects", "metric model rival", effects)


def checked(tag, n):
    data = {}
    for r in archive(tag, n):
        key = r["task"], r["seed"], r["model"]
        require(key not in data, (tag,"duplicate"))
        data[key] = r
    return data


def check177():
    records = checked(177, 272)
    for r in archive(176, 204):
        if r["outer"] != SMALL[0]:
            continue
        row = records[r["task"], r["seed"], "plain"]
        ref = r["components"][0]
        require(all(row[k] == ref[k] for k in ref if k != "raw_hash") and
                row["attribution"]["raw_hash"] == ref["raw_hash"], "177 historical baseline")
    small_tables(177, records, ARMS, CONTRASTS)
    return records


def check178():
    records = checked(178, 84)
    for r in archive(173, 84):
        if r["model"] == "ladder":
            r["attribution"]["method"] = "plain"
            records[r["task"], r["seed"], "plain"] = dict(r,model="plain",gates=[[0.]*4]*6)
    small_tables(178, records, ARMS, CONTRASTS)


def check179(old):
    methods = ("plain","nested","half")
    modes = ("raw","mix","project","both")
    points = {}
    for row in archive(179, 204):
        for mode in modes:
            r = dict(**row["arms"][mode], **row["cpu"][mode])
            m, suffix = r["model"].split("_")
            ref = old[r["task"],r["seed"],m]
            slack = max(.0005, 1.5/r["n_valid"]) if mode in ("mix","both") else .0005
            cutoff = .65*min(1.,sqrt(1500/r["n_train"])) if mode in ("project","both") else 0.
            require(mode == suffix and abs(r["drift"]) < 1e-10 and r["slack"] == slack
                    and r["cutoff"] == cutoff and (mode != "raw" or r["pred_hash"] == ref["pred_hash"])
                    and all(r[k] == ref[k] for k in ("path_losses","curves_hash","rounds","evaluated","gates")),
                    "179 crossing")
            points[r["task"],r["seed"],r["model"]] = r
    pairs = [(m+"_"+a,m+"_"+b) for m in methods for a,b in
             (("mix","raw"),("project","raw"),("both","mix"),("both","project"),("both","raw"))]
    pairs.extend((m+"_"+a,"plain_"+a) for m in methods[1:] for a in modes)
    small_tables(179,points,[m+"_"+a for m,a in product(methods,modes)],pairs)


def check180():
    cfg = _protocol(180)
    means, effects = [], []
    for key, row in zip(product(cfg["order"], cfg["sizes"]), archive(180, 15), strict=True):
        t,n = key
        records = row["records"]
        require((row["case"], row["size"]) == key and [r["rep"] for r in records] == list(range(512)),
                "180 replicates")
        for m in cfg["methods"]:
            risk = [r["risk"][m] for r in records]
            roots = [r["root"][m] for r in records if m in r["root"]]
            require(min(risk)>0 and all(0 <= p <= 1 for p in roots), "180 values")
            means.append(dict(case=t,n=n,model=m,logloss=mean(risk),se=stdev(risk)/sqrt(512),
                              root=mean(roots) if roots else None))
        for a,b in (("nested","local"),("nested","leaf"),("half","nested"),("nested","full")):
            d = [r["risk"][a]-r["risk"][b] for r in records]
            effects.append(dict(case=t,n=n,model=a,rival=b,delta=mean(d),se=stdev(d)/sqrt(512)))
    _csv(180,"means","case n model",means)
    _csv(180,"effects","case n model rival",effects)


def check183():
    cfg = _protocol(183)
    data = _protocol(143)["splits"]
    order, models, outers = cfg["order"], field.METHODS, cfg["outers"]
    require(len(order) == len(set(order)) == 34 and models == tuple(cfg["models"])
            and outers == [143011,143012,143013], "183 protocol")
    rows = {}
    draws = {}
    for r in archive(183,1020):
        t,s,m,o = (r[k] for k in ("task","seed","model","outer"))
        meta = data[t][str(o)]
        ids = {k:v for k,v in meta.items() if k not in ("counts","splits")}
        ids.update(split_hash=meta["splits"][str(s)], n_inner=meta["counts"][str(s)][0],
                   n_valid=meta["counts"][str(s)][1])
        selection = draws.setdefault((t,s), dict(training_hash=r["training_hash"], retained=r["n_train"]))
        field._fit(r, (t,s,m), dict(data={t:ids},train={t:{str(s):selection}}))
        require((t,s,m,o) not in rows and s in (o,o+3), "183 paired slots")
        rows[t,s,m,o] = r
    splits = []
    points = {}
    for o in outers:
        chunk = {}
        for t,m in product(order,models):
            pair = [rows[t,s,m,o] for s in (o,o+3)]
            p = _pair(*pair)
            p.update(outer=o,retained=p["n_train"])
            if m not in LIBS:
                for k in ("continued","joint","uses_two"):
                    p[k] = mean(r["structure"][k] for r in pair)
            chunk[t,m] = p
        _rank(chunk,order,models)
        for key,row in chunk.items():
            points.setdefault(key,[]).append(row)
        splits.extend(chunk.values())
    _csv(183,"splits","task model outer",splits)
    summary = {(t,m):pooled(items,task=t,model=m) for (t,m),items in points.items()}
    _rank(summary,order,models)
    _csv(183,"tasks","task model",list(summary.values()))
    means, effects, sensitivity = field._summaries(summary,dict(all=order))
    _csv(183,"means","panel model",means)
    _csv(183,"effects","panel model rival metric",effects)
    _csv(183,"sensitivity","panel rival",sensitivity)
    return rows


def check184(old):
    more = checked(184,136)
    require(not set(old).intersection(more), "184 new runs")
    small_tables(184,{**old,**more},(*ARMS,"leaf","leaf_half"),
                 (("nested","leaf"),("half","leaf_half"),("leaf","plain"),("leaf_half","plain")))


def check185(small):
    cfg = _protocol(185)
    panels = cfg["order"]
    methods = tuple(cfg["models"])
    require(methods == ("uniform",*field.METHODS) and len(set(sum(panels.values(),[]))) == 59,"185 panels")
    rows = small.copy()
    rows.update({(t,s,m,0):r for (t,s,m),r in checked(182,250).items()})
    for r in archive(185,84):
        t,s,o = r["task"],r["seed"],r.get("outer",0)
        ref = rows[t,s,"adaptive",o]
        require(r["model"] == "uniform" and r["schedule"] == "half" and ref["schedule"] == "mixed"
                and all(r[k] == ref[k] for k in ("training_hash","split_hash","data_hash","cutoff","slack"))
                and (t,s,"uniform",o) not in rows, "185 replaced fit")
        field.ladder._same(r,ref,(1,4))
        rows[t,s,"uniform",o] = r
    for (t,s,m,o),r in list(rows.items()):
        if m == "adaptive" and r["schedule"] == "half":
            rows[t,s,"uniform",o] = dict(r,model="uniform")
    verify_combined(185,rows,methods,panels)
    return rows


def verify_combined(tag,rows,methods,panels):
    splits, points = [], {}
    for panel, tasks in panels.items():
        for t,m in product(tasks,methods):
            parts = []
            for o in ((0,) if panel == "field" else (143011,143012,143013)):
                seeds = (o,o+3) if o else field.SEEDS
                pair = [rows[t,s,m,o] for s in seeds]
                item = _pair(*pair)
                if tag == 187:
                    for k in ("continued","joint","uses_two"):
                        item[k] = mean(r["structure"][k] for r in pair)
                del item["predict"],item["explain"]
                item.update(outer=o,panel=panel)
                parts.append(item)
            points[t,m] = pooled(parts,task=t,model=m,panel=panel)
            splits.extend(parts)
    all_tasks = panels["field"]+panels["small"]
    _rank(points,all_tasks,methods)
    _csv(tag,"splits","panel task model outer",splits)
    _csv(tag,"tasks","panel task model",list(points.values()))
    effects,means = [],[]
    for name,tasks in dict(**panels,all=all_tasks).items():
        means.extend(pooled([points[t,m] for t in tasks],model=m,panel=name) for m in methods)
        effects.extend(contrast(points,tasks,[("uniform",m) for m in methods[1:]],name))
    _csv(tag,"means","panel model",means)
    _csv(tag,"effects","panel model metric rival",effects)


def check186(old):
    points = {k:v for k,v in old.items() if k[2] in ("nested","half")}
    points.update(checked(186,136))
    small_tables(186,points,("nested","gain","ridge","half"),
                 (("gain","nested"),("half","ridge"),("ridge","nested"),("half","gain")))


def check187(combined):
    cfg = _protocol(187)
    require(cfg["order"] == _protocol(185)["order"] and cfg["modes"] == ["uniform","axis","shared"],
            "187 panels")
    points = {key:r for key,r in combined.items() if key[2]=="uniform"}
    for r in archive(187,508):
        t,s,o,m = r["task"],r["seed"],r.get("outer",0),r["model"]
        ref = points[t,s,"uniform",o]
        require(m in ("axis","shared") and r["schedule"]=="half" and (t,s,m,o) not in points
                and all(r[k]==ref[k] for k in ("training_hash","split_hash","data_hash","cutoff","slack")),
                "187 ablation")
        field.suite._attribution(r,(t,s,m))
        if m=="axis":
            field.ladder._same(r,ref,(0,2,4))
        require(all(p["joint" if m=="axis" else "uses_two"]==0 for p in r["structure"]["paths"]),
                "187 prohibited branch")
        points[t,s,m,o] = r
    verify_combined(187,points,tuple(cfg["modes"]),cfg["order"])


def verify(seal=False):
    digest = hashes()
    if not seal:
        require(digest == json.loads(MANIFEST.read_bytes()),"177–187 manifest")
    for n in (177,178):
        for path,h in json.loads((RESULTS/str(n)/"validation.json").read_bytes()).items():
            require(sha256((ROOT/path).read_bytes().replace(b"\r\n",b"\n")).hexdigest()==h, path)
    small = check177()
    check178()
    check179(small)
    check180()
    field.verify()
    records = check183()
    check184(small)
    combined = check185(records)
    check186(small)
    check187(combined)
    sensitivity.verify()
    if seal:
        with MANIFEST.open("x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(digest, indent=2, sort_keys=True)+"\n")
    require(digest == hashes() == json.loads(MANIFEST.read_bytes()), "Changed sources or artifacts")
    print(f"177–187 journals, summaries and {len(digest)} hashes verified.")


if __name__ == "__main__":
    require(sys.argv[1:] in ([],["--seal"]),"Expected no arguments or --seal")
    verify(sys.argv[1:] == ["--seal"])
