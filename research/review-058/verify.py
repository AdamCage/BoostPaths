"""Quick verification. Python standard library, no data access outside the repository."""
import csv
import hashlib
import json
from pathlib import Path
import re
from statistics import mean

HERE = Path(__file__).resolve().parent


def read(stem, n):
    with (HERE/(stem+".csv")).open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == n, stem
    return rows


def avg(data, field, **where):
    return mean(float(r[field]) for r in data if all(r[k] == str(v) for k,v in where.items()))


def digest(path):
    raw = path.read_bytes()
    if path.suffix in (".md",".py",".csv"):
        raw = raw.replace(b"\r\n",b"\n")
    return hashlib.sha256(raw).hexdigest()


def main():
    hashes = json.loads((HERE / "checksums.json").read_text(encoding="utf-8"))
    for name,value in hashes.items():
        assert digest(HERE / name) == value, name
    links = 0
    for doc in HERE.glob("*.md"):
        for link in re.findall(r"\]\(([^)]+)\)",doc.read_text(encoding="utf-8")):
            if "://" not in link and not link.startswith("#"):
                assert (HERE/link.split("#")[0]).exists(), (doc.name, link)
                links += 1
    print(len(hashes),"hashes and",links,"local links OK")
    scores = read("trajectory_real",3024)
    def stat(method, field):
        return avg(scores,field,method=method)
    assert abs(stat("path","test_ll")-stat("cat_default","test_ll")-.016699274)<1e-8
    for metric,sign in (("train_rough",-1),("w1_rough",-1),("train_rough16",1),("w1_rough16",1)):
        assert sign*(stat("path",metric)-stat("lgb",metric))>0
    rep = read("retrain",11760)
    assert len({(r["task"],r["r1"],r["r2"],r["method"]) for r in rep})==len(rep)
    assert min(int(r["n"]) for r in rep)>0
    for a,b,n in (("path","lgb",18),("cat_pre750","cat_default",42)):
        task = {}
        for r in rep:
            if r["method"] in (a,b):
                task.setdefault(r["task"],{a:[],b:[]})[r["method"]].append(float(r["logit_bend"]))
        assert len(task)==42 and sum(mean(v[a])<mean(v[b]) for v in task.values())==n
    comp = read("compression",336)
    assert sum(int(r["reduced"]) for r in comp)==10194247
    assert max(float(r["logit_error"]) for r in comp)<1e-12
    roots = read("roots",672)
    assert not any(int(r["eligible_058"]) for r in roots)
    assert sum(r["setting"]=="56" and r["distinct"]=="1" for r in roots)==177
    res = read("phases",264)
    assert max(abs(float(r["risk"])-sum(float(r[k]) for k in ("bias","variance","entropy")))
               for r in res)<1e-12
    histories = read("phase_runs",4224)
    for r in res:
        if r["step"] in ("33","65"):
            assert abs(float(r["risk"])-avg(histories,"risk",**{k:r[k] for k in ("n","world","mode","step")})) < 1e-12
    fresh = read("replication",56)
    for world in ("additive","interaction"):
        def diff(k, control):
            return avg(fresh,"delta",world=world,a="late_mix",b=control,measure=k)
        assert diff("risk","plain") < 0 < diff("risk","late_zero") < .01
        assert diff("var","plain") < 0 < diff("var","late_zero")
        assert all(diff(k,"late_zero") < 0 for k in ("H","W","S","WS"))
        print(world,"late_mix - late_zero",diff("risk","late_zero"))
    feature_rows = read("features",576)
    assert len({(r["world"],r["mode"],r["r"]) for r in feature_rows})==576
    contrasts = read("feature_contrasts",56)
    for row in contrasts:
        def feature_avg(m):
            return avg(feature_rows,row["measure"],world=row["world"],mode=m)
        assert abs(feature_avg(row["a"])-feature_avg(row["b"])-float(row["delta"]))<1e-12
    for row in feature_rows:
        truth = (1,0,-1,0,1,-1)
        coef = [float(row[f"c{j}{k}"]) for j in range(2) for k in range(3)]
        assert abs(sum((a-b)**2 for a,b in zip(coef,truth))/4-float(row["err"]))<1e-12
    for w in ("additive","interaction"):
        def delta(k):
            return avg(contrasts,"delta",world=w,a="push_mix",b="fast_mix",measure=k)
        assert delta("H")>0 and delta("turn")>0
        assert (delta("err")<0)==(w=="interaction")
    assert abs(delta("first")-.4375)<1e-12
    print("All checks passed")


if __name__ == "__main__":
    main()
