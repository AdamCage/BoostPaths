"""Verify the frozen bundle and recompute scores through the public estimator."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
import warnings

import run
from run import HERE, np, pd, db
import decomp
import decomp_summary
import sensitivity
import summarize as stats

ROOT=HERE.parents[1]
MANIFEST=HERE/"manifest.json"


def digest(path):
    data=path.read_bytes()
    if path.suffix!=".png":
        data=data.replace(b"\r\n",b"\n")
    return sha256(data).hexdigest()


def bundle():
    items=[f for f in HERE.iterdir() if f.is_file() and f!=MANIFEST and
           f.suffix in (".md",".json",".csv",".py",".png")]
    items += [ROOT/"src"/"boostpaths"/(n+".py") for n in
              ("direction","direction_calibration","direction_kernel","label_budget")]
    items += [ROOT/"tests"/(n+".py") for n in ("test_direction","test_direction_oracle")]
    items += [HERE.parent/"development-registry.csv", ROOT/"env/regularization/uv.lock",
              HERE.parent/"strategy_review/candidate.md", HERE.parent/"strategy_review/stress.py"]
    return {f.relative_to(ROOT).as_posix():digest(f) for f in sorted(items)}


def verify_inputs():
    assert Path.cwd()==ROOT and Path(db.__file__).resolve().parent==ROOT/"src/boostpaths"
    for label in ["real","sim","sensitivity","decomp"]:
        inputs=decomp.inputs() if label=="decomp" else run.signature()
        if label=="sensitivity":
            inputs["sensitivity.py"]=digest(HERE/"sensitivity.py")
        assert inputs==json.loads((HERE/(label+"_inputs.json")).read_text()),label
    for f in HERE.glob("*.md"):
        for link in re.findall(r"\[[^]]*\]\(([^) ]+)\)",f.read_text(encoding="utf-8")):
            if "://" not in link and not link.startswith("#"):
                path=link.split("#")[0]
                assert (HERE/path).exists() or HERE/path==MANIFEST,(f,link)


def check_model(x,y,xt,t,folds,seed,row):
    errors,coefs=[],[]
    mismatches=0
    for mode in run.NAMES:
        with warnings.catch_warnings(record=True) as events:
            warnings.simplefilter("always")
            model=db.CalibratedDirectionBoost(seed=seed,strength=float(mode=="direction"))
            model.fit(x,y,folds=folds)
        assert all("Refining affine" in str(e.message) for e in events)
        if folds:
            # The public API holds a contiguous OOF vector. run.fit_all selects a
            # strided column from a grid, so a last-bit change can switch solvers.
            mismatches+=int(len(events)!=row["refined_"+mode])
            coefs.extend(abs(model.coef_-row[["slope_"+mode,"offset_"+mode]].to_numpy(dtype=float)))
        assert model.fallback_==bool(row.fallback)
        for tag,predictor in [("cal_"+mode,model),(mode,model.model_ if folds else model)]:
            z=predictor.decision_function(xt)
            p=predictor.predict_proba(xt)[:,1]
            loss=(np.logaddexp(0.,z)-t*z).mean()
            bs=np.mean((p-t)**2+t*(1-t))
            errors.extend([abs(loss-row[tag]),abs(bs-row["bs_"+tag])])
    assert np.isfinite(errors).all() and max(errors)<1.e-7
    assert np.isfinite(coefs).all() and max(coefs,default=0.)<1.e-6
    return max(errors),max(coefs,default=0.),mismatches


def replay():
    real=stats.read("real_runs").set_index(stats.KEY)
    raw=stats.read("sim_runs").set_index(stats.SM)
    tuned=stats.read("sensitivity_runs").set_index(["task","repeat"])
    worst=[]
    count=0
    for job in run.real_data.jobs():
        s,task,r,B,x,y,tr,te,folds,seed=job
        row=real.loc[(s,task,r,B)]
        assert row.train_hash==run.real_data.index_hash(tr)
        assert row.test_hash==run.real_data.index_hash(te)
        assert row.seed==seed and row.fallback==int(not folds)
        if s=="base" and task in ("adult","mammography","chess","sonar") and r==0:
            f0=db.pilot_factor(x[tr],y[tr],seed+3*8192)
            f1,_=sensitivity.pilot_and_bag(x[tr],y[tr],x[te],seed+3*8192)
            np.testing.assert_array_equal(f0,f1)
            saved=tuned.loc[(task,r)]
            for k,v in sensitivity.one(job).items():
                if k not in ("task","repeat","train_hash"):
                    np.testing.assert_allclose(v,saved[k],rtol=0.,atol=1.e-10)
            count+=1
        elif not (row.fallback or row.refined_zero==1 or row.refined_direction==1 or
                  (s=="sizes" and task=="adult" and r==0)):
            continue
        worst.append(check_model(x[tr],y[tr],x[te],y[te].astype(float),folds,seed,row))
    assert count==4 and len(worst)>=9
    for w in run.sim_data.WORLDS:
        key=(w,0,128,12)
        x,y,xt,t,_,folds,seed=run.sim_data.draw(*key)
        worst.append(check_model(x,y,xt,t,folds,seed,raw.loc[key]))
    print(len(worst),"public API replays plus",count,"grid replays, max score deviation",
          max(v[0] for v in worst))


def check_diagnostics():
    data=stats.read("decomp_runs")
    assert len(data)==2560 and len(stats.read("decomp_training"))==512
    stats.write("decomp_means",decomp_summary.describe(data),True)
    pairs=[]
    for right in decomp.MODES[1:]:
        for (world,panel),frame in data.groupby(["world","panel"],sort=False):
            pairs.append(decomp_summary.compare(frame,panel,right,world))
        pairs.append(decomp_summary.compare(data.loc[data.panel=="all"],"all",right,"equal"))
    stats.write("decomp_pairs",pd.DataFrame(pairs),True)
    costs=stats.read("cost_runs")
    assert len(costs)==27 and not costs.duplicated(["task","repeat","method"]).any()
    ref=stats.observed()[1].set_index(["task","repeat"])
    for row in costs.itertuples():
        assert abs(row.loss-ref.loc[(row.task,row.repeat),row.method])<1.e-10


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze",action="store_true",help="Rebuild the digest list after all checks")
    args=parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run checks without Python optimization flags")
    verify_inputs()
    initial=bundle()
    if not args.freeze:
        saved=json.loads(MANIFEST.read_text())
        diff=[k for k in set(saved)|set(initial) if saved.get(k)!=initial.get(k)]
        assert not diff,diff
    for part in ["real_cat.py","real_cat_audit.py","sim_cat_check.py","decomp_check.py",
                 "regression.py","summarize.py --verify","rms.py","api_audit.py"]:
        name,*params=part.split()
        proc=subprocess.run([sys.executable,"-B",str(HERE/name),*params],
                            stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        if proc.returncode:
            print(proc.stdout.decode(errors="replace"))
            proc.check_returncode()
        print("OK",part,flush=True)
    check_diagnostics()
    replay()
    assert initial==bundle()
    if args.freeze:
        MANIFEST.write_text(json.dumps(initial,indent=2)+"\n",encoding="utf-8")
    print("Verified",len(initial),"files")


if __name__=="__main__":
    main()
