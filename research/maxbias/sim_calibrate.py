"""Post hoc OOF calibration and shuffled control on exactly the 061 simulations."""
import simulation as sim
from simulation import HERE, LAWS, REPEATS, np, pd, t, expit, sha256, MaxBiasBoost
from concurrent.futures import ProcessPoolExecutor, as_completed
from sklearn.model_selection import StratifiedKFold
import argparse

MODES=sim.MODES+("shuffle",)
KEY=["law","repeat","seed"]


def one(key):
    law,j=key
    x,y,xt,truth,seed=sim.draw(law,j)
    p=expit(truth)
    assert seed>=24576 and min(y.sum(),len(y)-y.sum())>=3
    cvseed=int(np.random.default_rng([610933,LAWS.index(law),j,4]).integers(1<<30))
    folds=list(StratifiedKFold(3,shuffle=True,random_state=cvseed).split(x,y))
    fold_hash=sha256(b"".join(v.astype("<i8").tobytes() for _,v in folds)).hexdigest()
    rows=[]
    for mode in MODES:
        # The public calibrated estimator adds 24576 for the final fit.
        model=MaxBiasBoost(mode=mode,seed=seed-24576,calibrate=True).fit(x,y,folds=folds)
        assert not model.fallback_
        raw=model.raw_margin(xt)
        z=model.decision_function(xt)
        a,b=model.coef_
        np.testing.assert_allclose(z,a*raw+b,rtol=0.,atol=1.e-13)
        direct=sim.fit(x,y,mode,seed).raw_margin(xt)
        np.testing.assert_array_equal(raw,direct)
        row=dict(law=law,repeat=j,seed=seed,mode=mode,cvseed=cvseed,fold_hash=fold_hash,
                 raw_sha256=sha256(raw.astype("<f8").tobytes()).hexdigest(),
                 max_raw_error=float(np.max(abs(raw-direct))),slope=a,intercept=b)
        for tag,v in (("raw",raw),("cal",z)):
            row[tag]=np.mean(np.logaddexp(0.,v)-p*v)
            row["bs_"+tag]=np.mean((expit(v)-p)**2+p*(1.-p))
        rows.append(row)
    return rows


def read(name):
    return pd.read_csv(HERE/name,keep_default_na=False,na_values=[""])


def validate(df):
    assert len(df)==len(LAWS)*REPEATS*len(MODES)
    assert set(df["mode"])==set(MODES) and set(df.law)==set(LAWS)
    assert not df.duplicated(KEY+["mode"]).any() and df.max_raw_error.eq(0.).all()
    assert df.groupby(KEY).fold_hash.nunique().eq(1).all()
    assert (df.slope>=0).all() and df.raw_sha256.str.len().eq(64).all()
    assert np.isfinite(df[["raw","cal","bs_raw","bs_cal","slope","intercept"]]).all().all()
    previous=read("simulation_runs.csv").set_index(KEY).sort_index()
    for m in MODES:
        g=df[df["mode"]==m].set_index(KEY).sort_index()
        assert g.index.equals(previous.index)
        if m!="shuffle":
            np.testing.assert_allclose(g.raw,previous["loss_"+m],rtol=0.,atol=1.e-12)
            np.testing.assert_allclose(g.bs_raw,previous["brier_"+m],rtol=0.,atol=1.e-12)


def summary(df):
    records=[]
    def record(law,metric,term,a,paired):
        assert len(a)==REPEATS
        se=a.std(ddof=1)/np.sqrt(len(a))
        width=t.ppf(.975,len(a)-1)*se
        records.append(dict(law=law,metric=metric,term=term,n=len(a),mean=a.mean(),
                            low=a.mean()-width,high=a.mean()+width,
                            wins=int((a<-1.e-12).sum()) if paired else np.nan))
    for law in LAWS:
        part=df[df.law==law]
        for metric in ("raw","cal","bs_raw","bs_cal","slope","intercept"):
            z=part.pivot(index="repeat",columns="mode",values=metric)
            for mode in MODES:
                record(law,metric,mode,z[mode],False)
            if metric not in ("slope","intercept"):
                for m in ("fb","gate","shuffle"):
                    record(law,metric,"max-"+m,z["max"]-z[m],True)
    return pd.DataFrame(records)


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--check",action="store_true")
    args.add_argument("--workers",type=int,default=4)
    cfg=args.parse_args()
    if not cfg.check:
        jobs=[(law,j) for law in LAWS for j in range(REPEATS)]
        records={}
        with ProcessPoolExecutor(cfg.workers) as pool:
            pending={pool.submit(one,key):key for key in jobs}
            for f in as_completed(pending):
                records[pending[f]]=f.result()
                if len(records)%24==0:
                    print(len(records),"/",len(jobs),flush=True)
        rows=pd.DataFrame([row for key in jobs for row in records[key]])
        validate(rows)
        rows.to_csv(HERE/"sim_cal_runs.csv",index=False,lineterminator="\n")
        summary(rows).to_csv(HERE/"sim_cal_summary.csv",index=False,lineterminator="\n")
    rows=read("sim_cal_runs.csv")
    validate(rows)
    table=read("sim_cal_summary.csv")
    pd.testing.assert_frame_equal(summary(rows),table,check_exact=False,atol=1.e-12,rtol=1.e-12)
    print(table[(table.metric=="cal")&table.term.str.startswith("max-")].to_string(index=False))
