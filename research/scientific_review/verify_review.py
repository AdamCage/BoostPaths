"""Offline checks for the scientific review, Python 3.11+ standard library only."""
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def rows(name):
    with (HERE / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def check(ok, *info):
    if not ok:
        raise ValueError(info)


def verify_files():
    sums = json.loads((HERE / "checksums.json").read_text(encoding="utf-8"))
    for name, digest in sums.items():
        check(hashlib.sha256((HERE / name).read_bytes()).hexdigest()==digest, name)
    links = 0
    for p in HERE.glob("*.md"):
        for link in re.findall(r"\]\(([^)]+)\)",p.read_text(encoding="utf-8")):
            if not link.startswith(("https://","http://","#")):
                check((p.parent/link.split("#")[0]).is_file(),p.name,link)
                links += 1
    print(len(sums), "hashed files and", links, "local links OK")


def load_pilot(name, expected):
    data = defaultdict(list)
    unique = set()
    raw = rows(name)
    check(len(raw)==expected, name)
    for r in raw:
        k = (int(r["budget"]), r["task"], r["method"], r.get("policy","cv"))
        identity = k + (int(r["repeat"]),)
        check(identity not in unique and 0 <= identity[-1] < 6, identity)
        unique.add(identity)
        value = float(r["logloss"])
        check(math.isfinite(value) and value>=0, k)
        data[k].append(value)
        if "cv_grid" in r:
            grid = list(map(float,r["cv_grid"].split()))
            i = grid.index(min(grid))
            check(len(grid)==24 and int(r["profile"])==i//6 and
                  int(r["trees"])==[5,10,20,40,80,160][i%6] and float(r["cv_loss"])==min(grid), identity)
    check(all(len(x)==6 for x in data.values()), name)
    return {k: mean(v) for k,v in data.items()}


def contrast(data,b,m,c,rounded,wins):
    tasks = {k[1] for k in data if k[0]==b and k[2]==m}
    d = [data[b,t,m,"cv"]-data[b,t,c,"cv"] for t in sorted(tasks)]
    check(len(d)==(42 if b==128 else 22) and sum(x<0 for x in d)==wins and
          abs(mean(d)-rounded)<=.0000005,b,m,c,mean(d),wins)
    print(f"B={b}: {m} - {c} = {mean(d):+.6f}, {wins}/{len(d)}")


def main():
    verify_files()
    narrow = load_pilot("pilot_runs.csv",6144)
    expanded = load_pilot("tuning_runs.csv",2304)
    more = load_pilot("random_runs.csv",2304)
    check(not (expanded.keys() & more.keys()), "duplicate methods")
    expanded.update(more)
    contrast(narrow,128,"path","lgb",-.000803,29)
    for spec in [(128,"path","lgb",-.000578,25), (512,"path","lgb",.002335,8),
                 (128,"shuffle","lgb",-.004387,28), (512,"shuffle","lgb",.007105,7),
                 (128,"shuffle2","lgb",-.003773,28), (512,"shuffle2","lgb",.007255,6),
                 (128,"path","cat_random",.010272,7), (128,"path","extra",.010074,10),
                 (128,"shuffle","cat_random",.006464,11), (128,"shuffle","extra",.006266,11)]:
        contrast(expanded,*spec)
    native = rows("native_probe.csv")
    check(sum(int(r["fits"]) for r in native)==828 and
          sum(int(r["winners_checked"] or 0) for r in native)==444148,"native probe")
    check(len(rows("deletion_probe.csv"))==112 and len(rows("empirical_logistic.csv"))==160,
          "additional controls")
    print("All checks passed")


if __name__=="__main__":
    main()
