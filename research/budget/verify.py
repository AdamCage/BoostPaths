"""Check provenance, pairing, derived statistics, optionally refit all proposed variants."""
from panel import ROOT, HERE, digest
import sys
sys.path.insert(0,str(HERE))  # Other studies also have run.py and analysis.py.
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import pandas as pd
import run
import analysis as an

read=an.read


def check_inputs():
    for src in ("cat","extra","budget","sim","sizes"):
        doc=json.loads((HERE/(src+"_inputs.json")).read_text())
        if src in ("budget","sim","sizes"):
            assert doc==run.signature()
        for f,h in doc["sha256_lf"].items():
            assert digest(ROOT/f)==h,f
    old=HERE.parent/"direction"
    doc=json.loads((old/"sim_cat_meta.json").read_text())
    assert digest(old/"sim_data.py")==doc["sha256_lf"]["sim_data.py"]


def check_series(series,refit):
    df=read(HERE/(series+"_runs.csv"))
    assert not df.duplicated(run.KEY).any()
    assert np.isfinite(df[["logloss","raw","brier","slope","intercept","mean_k"]]).all().all()
    assert (df.logloss>=0).all() and df.brier.between(0.,1.).all() and (df.slope>=0).all()
    assert df.mean_k.between(0.,16.).all() and (df.trials<=16*df.reached).all()
    assert (df[df.fallback==1].trials==0).all()
    grids=run.grid(series)
    expected=[]
    jobs=list(run.all_jobs(series))
    for job in jobs:
        info,x,y,xt,target,folds,group=run.unpack(job)
        if folds:
            np.testing.assert_array_equal(np.sort(np.concatenate([v for _,v in folds])),np.arange(len(y)))
            for a,v in folds:
                np.testing.assert_array_equal(np.sort(np.r_[a,v]),np.arange(len(y)))
        else:
            assert min(y.sum(),len(y)-y.sum())<3
        if series=="sim":
            info.update(n_group=int(group.sum()),test_rate=target.mean())
        else:
            info.update(n_eval_positive=int(target.sum()))
        expected.append(info)
    e=pd.DataFrame(expected)
    assert len(e)==dict(budget=168,sizes=352,sim=512)[series]
    key=run.KEY[:-1]
    expected_df=e.merge(pd.DataFrame({"model":list(grids)}),how="cross")
    cols=[c for c in expected_df if c in df and not (series=="sim" and c in ("train_hash","test_hash"))]
    def check(left,right,columns,keys):
        a,b=[d[columns].sort_values(keys).reset_index(drop=True) for d in (left,right)]
        pd.testing.assert_frame_equal(a,b,check_dtype=False,check_exact=False,atol=1.e-13,rtol=0.)
    check(df,expected_df,cols,run.KEY)
    if series=="sim":
        cat=read(HERE.parent/"direction/sim_cat_runs.csv").rename(columns={
            "world":"task","r":"repeat","positives":"n_positive"})
        check(cat,e[e.p==12],["task","repeat","B","p","seed","n_positive","fallback",
                            "n_group","test_rate"],["task","repeat"])
    else:
        for path in ([HERE/"cat.csv",HERE/"extra.csv"] if series=="budget" else
                     [HERE.parent/"direction/real_cat_runs.csv"]):
            cat=read(path).query("series==@series").rename(columns={"n_features":"p"})
            check(cat,e,[c for c in e if c in cat],key)
        if series=="budget":
            cat=read(HERE/"cat.csv")
            assert cat.kkt.max()<1.e-4 and cat.coef_error.max()<1.e-6
            assert np.isfinite(cat.std_cal).all() and len(set(cat.train_hash))==168
            geo=read(HERE/"geometry.csv")
            assert len(geo)==336 and not geo.duplicated(["task","repeat","part"]).any()
            g=geo.groupby(["task","repeat"]).reached.sum().sort_index()
            count=df[df.model=="A"].set_index(["task","repeat"]).reached.sort_index()
            np.testing.assert_array_equal(g,count)
        if series=="sizes":
            assert e.groupby(["task","repeat"]).test_hash.nunique().max()==1
            prev={}
            for job in jobs:
                k=job[1:3]
                if k in prev:
                    np.testing.assert_array_equal(prev[k],job[6][:len(prev[k])])
                prev[k]=job[6]
    if refit:
        with ProcessPoolExecutor(refit) as pool:
            rows=[row for batch in pool.map(run.one,jobs) for row in batch]
        check(df,pd.DataFrame(rows),[c for c in df if c!="seconds" and
              not (series=="sim" and c in ("train_hash","test_hash"))],run.KEY)
    print(series,len(e),"paired splits,",len(df),"variants; fallback",e.fallback.sum(),
          "refit",bool(refit),flush=True)


def check_summaries():
    files=["effects","tasks","summary","costs","sim_effects"]
    before={f:read(HERE/(f+".csv")) for f in files}
    outputs={}
    save=an.save
    try:
        an.save=lambda rows,name:outputs.update({name:pd.DataFrame(rows)})
        an.main()
    finally:
        an.save=save
    for name in files:
        pd.testing.assert_frame_equal(before[name],outputs[name].rename_axis(columns=None),check_dtype=False,
                                      check_exact=False,rtol=1.e-12,atol=1.e-13)
    # Independent aggregation of both primary contrasts.
    runs=read(HERE/"budget_runs.csv")
    cat=read(HERE/"cat.csv")
    z=runs.pivot(index=["task","repeat"],columns="model",values="logloss")
    z["Cat"]=cat.set_index(["task","repeat"]).std_cal
    from scipy.stats import ttest_1samp
    for right in ("F","Cat"):
        x=(z.A-z[right]).groupby(level="task").mean()
        assert len(x)==42 and not x.isna().any()
        e=before["effects"].query("series=='budget' and metric=='logloss' and subset=='all'")
        row=e[e.term=="A-"+right].iloc[0]
        np.testing.assert_allclose(row.delta,x.mean(),rtol=0,atol=1.e-14)
        ci=ttest_1samp(x,0.).confidence_interval(.975)
        np.testing.assert_allclose([row.low975,row.high975],ci,rtol=0,atol=1.e-13)
        assert row.wins==sum(x<-1.e-12) and row.harm==sum(x>.01)
    print("All saved summaries and paired primary intervals verified.")


def diagnostics():
    rows=read(HERE/"root_rows.csv")
    keys=["task","repeat","p","seed"]
    curves=read(HERE/"root_curve.csv").pivot(index=keys,columns="k",values="exact")
    assert len(rows)==len(curves)==512 and list(curves.columns)==list(range(2,17))
    data=rows.set_index(keys).loc[curves.index]
    np.testing.assert_allclose(data.optimum,curves.min(axis=1),rtol=0.,atol=1.e-12)
    for k,target in (("k","regret"),("k_bound","regret_bound")):
        val=curves.to_numpy()[np.arange(len(rows)),data[k].to_numpy()-2]
        np.testing.assert_allclose(data[target],val,rtol=0.,atol=1.e-12)
    assert rows.pairs.sum()==4551680 and (rows.q<rows.q_proxy).all()
    signal=rows[rows.task!="null"]
    assert len(signal)==448 and (signal.k_opt==16).sum()==441 and signal.matches.sum()==193
    assert (signal.A_proxy<signal.A).sum()==280
    assert (signal[signal.task=="rare"].k==2).sum()==63
    geo=read(HERE/"geometry.csv").groupby("part")[["selected","changed"]].sum()
    assert geo.loc["root"].tolist()==[256512,1205]
    assert geo.loc["deeper"].tolist()==[605814,1190]
    print("Root risk curves and trajectory-change counts verified.")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable all checks.")
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--refit",type=int,default=0,help="number of workers for complete SearchBoost replay")
    args=arg.parse_args()
    check_inputs()
    for series in ("budget","sizes","sim"):
        check_series(series,args.refit)
    check_summaries()
    diagnostics()
