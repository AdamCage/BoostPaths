"""Verify the frozen study, rescore the main decision and replay selected fits."""
import argparse
import csv
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import math
import re
from statistics import mean, stdev
import subprocess
import sys

import experiment
from experiment import np, pd, HERE, OLD, ROOT, read, m
from scipy.stats import t


MANIFEST=HERE/"manifest.json"


def bundle():
    files=[f for f in HERE.iterdir() if f.is_file() and f!=MANIFEST and
           f.suffix in (".py",".md",".csv",".png",".json")]
    files.extend(ROOT/"src"/"boostpaths"/(n+".py") for n in
                 ("direction","direction_kernel","direction_calibration","symmetric",
                  "symmetric_kernel","label_budget"))
    files.extend(ROOT/"tests"/(n+".py") for n in
                 ("test_symmetric","test_symmetric_oracle","test_strong_factorial"))
    files.extend(OLD/v for v in ("real_runs.csv","real_cat_runs.csv","sim_cat_runs.csv",
            "real_data.py","sim_data.py","summarize.py","design.md"))
    files.extend([ROOT/"research/development-registry.csv", ROOT/"experiments/054.json",
                  ROOT/"env/regularization/uv.lock"])
    result={}
    for path in sorted(files):
        buf=path.read_bytes()
        if path.suffix!=".png":
            buf=buf.replace(b"\r\n",b"\n")
        result[path.relative_to(ROOT).as_posix()]=sha256(buf).hexdigest()
    return result


def csv_rows(file):
    with file.open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def raw_gates():
    # Independent aggregation from the individual split scores, not the fitted summaries.
    checks={(r["series"],r["candidate"],r["check"]):r for r in csv_rows(HERE/"gates.csv")}
    assert len(checks)==54
    def validate(series,method,metrics):
        for name,(value,op,cut) in metrics.items():
            row=checks.pop((series,method,name))
            assert abs(float(row["value"])-value)<1.e-11 and float(row["cut"])==cut and row["op"]==op
            assert (row["passed"]=="True")==((value<cut) if op=="<" else (value<=cut))

    def idx(row):
        return row["task"],row["repeat"],row["train_hash"],row["test_hash"],row["seed"]
    for series,n in [("base",8),("fresh",4)]:
        file=OLD/"real_cat_runs.csv" if series=="base" else HERE/"fresh_cat_runs.csv"
        cat={idx(row):float(row["std_cal"]) for row in csv_rows(file) if row["series"]==series}
        rows=csv_rows(HERE/(series+"_runs.csv"))
        assert len(rows)==len(cat)==42*n
        for method in ("base","angle","adapt_base","adapt_angle"):
            a="cal_"+method
            ctrl="cal_old" if method.endswith("base") else a.replace("angle","base")
            d=defaultdict(list)
            for r in rows:
                d[r["task"]].append(float(r[a])-cat[idx(r)])
            assert len(d)==42 and all(len(v)==n for v in d.values())
            v=list(map(mean,d.values()))
            hi=mean(v)+stdev(v)*t.ppf(.975,41)/math.sqrt(42)
            benefit=mean(float(r[a])-float(r[ctrl]) for r in rows)
            tests=dict(superiority_U=(hi,"<",0.),target_mean=(mean(v),"<=",-.003),
                beats_control=(benefit,"<",0.),max_loo=(max(mean(v[:i]+v[i+1:]) for i in range(42)),"<",0.),
                harm=(sum(x>.01 for x in v)/42,"<=",.10))
            if method.endswith("angle"):
                tests["beats_shuffle"]=(mean(float(r[a])-float(r[a.replace("angle","shuffle")]) for r in rows),"<",0.)
            elif series=="fresh":
                tests["competitive_U"]=(hi,"<",.003)
                tests["competitive_old"]=(benefit,"<",0.)
            validate(series,method,tests)
    d=defaultdict(list)
    for r in csv_rows(HERE/"sim_runs.csv"):
        if r["p"]=="12":
            d[r["task"]].append(r)
    assert len(d)==8 and all(len(v)==32 for v in d.values())
    def error(world,b="base",prefix="cal_"):
        return mean(float(r[prefix+"angle"])-float(r[prefix+b]) for r in d[world])
    validate("sim","angle",dict(target_mean=(mean(map(error,d)),"<=",-.001),
        beats_shuffle=(mean(error(w,"shuffle") for w in d),"<",0.),
        max_loo=(max(mean(error(w) for w in d if w!=drop) for drop in d),"<",0.),
        rare=(error("rare"),"<=",.003),null=(error("null"),"<=",.003),
        rare_group=(error("rare",prefix="group_cal_"),"<=",.003)))
    assert not checks
    print("All 54 decisions independently verified",flush=True)


def check_splits():
    import fresh_cat
    fresh=read(HERE/"fresh_cat_checks.csv").set_index(["task","repeat"])
    sig=experiment.signature()
    for series in ("base","fresh","sizes","sim"):
        assert sig==json.loads((HERE/(series+"_inputs.json")).read_text())
        data=read(HERE/(series+"_runs.csv")).set_index(experiment.KEY)
        seen=set()
        for job in experiment.jobs(series):
            _,task,r,B,x,y,tr,te,folds,seed=job
            p=x if series=="sim" else x.shape[1]
            key=(series,task,r,B,p)
            assert key not in seen
            seen.add(key)
            row=data.loc[key]
            if series=="sim":
                x,y,xt,prob,group,folds,seed=experiment.sim_data.draw(task,r,B,p)
                assert abs(row.test_rate-prob.mean())<1.e-12 and group.sum()==row.n_group
                labels=y
            else:
                assert row.train_hash==experiment.real_data.index_hash(tr)
                assert row.test_hash==experiment.real_data.index_hash(te)
                assert not np.intersect1d(tr,te).size and len(tr)==B
                labels=y[tr]
                if series=="fresh":
                    assert fresh.loc[(task,r),"fold_hash"]==fresh_cat.fold_hash(folds)
            assert row.seed==seed and row.fallback==int(not folds)
            assert row.n_positive==labels.sum()
            assert bool(folds)==(min(labels.sum(),B-labels.sum())>=3)
            if folds:
                assert all(np.array_equal(np.sort(np.r_[a,v]),np.arange(B)) for a,v in folds)
                assert np.array_equal(np.sort(np.concatenate([v for _,v in folds])),np.arange(B))
        assert len(seen)==len(data)
        assert not data.miss.any() and data.max_norm_error.max()<1.e-11
        print("Checked",series,len(data),"inputs",flush=True)


def replay():
    worst=0.
    for series in ("sizes","sim"):
        frame=read(HERE/(series+"_runs.csv")).set_index(experiment.KEY)
        for job in experiment.jobs(series):
            if series=="sizes":
                selected=job[1] in ("tictactoe","adult") and job[2]==0
            else:
                selected=job[1] in ("rare","interaction","null") and job[2]==0
            if not selected:
                continue
            row=experiment.one(job)
            ref=frame.loc[tuple(row[k] for k in experiment.KEY)]
            for k,value in row.items():
                if k in experiment.KEY or k in ("seconds","refines") or isinstance(value,str):
                    continue
                err=abs(float(value)-float(ref[k]))
                assert err<1.e-7,(series,k,err)
                worst=max(worst,err)
    print("Maximum replay deviation",worst)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze",action="store_true",help="Replace digest list only after validation")
    parser.add_argument("--replay",action="store_true",help="Extra classifier fits")
    args=parser.parse_args()
    if not __debug__ or Path.cwd()!=ROOT or Path(m.__file__).resolve().parent!=ROOT/"src/boostpaths":
        raise RuntimeError("Run from project root, without -O, with the local boostpaths")
    source=bundle()
    if not args.freeze:
        old=json.loads(MANIFEST.read_text())
        diff=[k for k in set(source)|set(old) if source.get(k)!=old.get(k)]
        assert not diff,diff
    for f in HERE.glob("*.md"):
        for link in re.findall(r"\[[^]]*\]\(([^) ]+)\)",f.read_text(encoding="utf-8")):
            if "://" not in link and not link.startswith("#"):
                path=link.split("#")[0]
                assert (HERE/path).exists() or HERE/path==MANIFEST,(f,link)
    check_splits()
    raw_gates()
    commands=["screen.py","fresh_check.py","factorial_summary.py","bag_check.py","public_check.py",
              "aggregate_summary.py","analysis.py --verify","robustness.py --verify"]
    for command in commands:
        name,*params=command.split()
        if args.replay and name in ("public_check.py","aggregate_summary.py","factorial_summary.py",
                                    "fresh_check.py","bag_check.py"):
            params.append("--replay")
        proc=subprocess.run([sys.executable,"-B",str(HERE/name),*params],
                            stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        if proc.returncode:
            print(proc.stdout.decode(errors="replace"))
            proc.check_returncode()
        print("OK",name,*params,flush=True)
    if args.replay:
        replay()
    assert bundle()==source
    if args.freeze:
        MANIFEST.write_text(json.dumps(source,indent=2)+"\n",encoding="utf-8")
    print("Verified",len(source),"files",flush=True)


if __name__=="__main__":
    main()
