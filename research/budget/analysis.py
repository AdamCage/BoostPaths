"""Matched comparisons. Tasks, not repeated splits, are the real-data units."""
from panel import HERE
import numpy as np
import pandas as pd
from scipy.stats import t


def read(path):
    return pd.read_csv(path,keep_default_na=False,na_values=[""])


def save(rows,name):
    pd.DataFrame(rows).to_csv(HERE/(name+".csv"),index=False,lineterminator="\n")


def describe(u,*,higher=False):
    v=np.asarray(u,dtype=float)
    v=v[np.isfinite(v)]
    n=len(v)
    assert n>1
    d=v.mean()
    se=v.std(ddof=1)/np.sqrt(n)
    w=t.ppf(.975,n-1)*se
    c=t.ppf(.9875,n-1)*se
    loo=(v.sum()-v)/(n-1)
    loss_delta=-v if higher else v
    return dict(n=n,delta=d,low=d-w,high=d+w,low975=d-c,high975=d+c,
                median=np.median(v),wins=sum(loss_delta<-1.e-12),ties=sum(abs(v)<=1.e-12),
                harm=sum(loss_delta>.01),loo_low=loo.min(),loo_high=loo.max())


def real(series,extra=True):
    df=read(HERE/(series+"_runs.csv"))
    path=HERE/"cat.csv" if series=="budget" else HERE.parent/"direction/real_cat_runs.csv"
    ref=read(path).query("series==@series")
    key=["task","repeat","B"]
    ref=ref.rename(columns={"std_cal":"logloss","std_full":"raw","bs_std_cal":"brier",
                            "auc_std_cal":"auc","n_features":"p"})
    metrics=["logloss","raw","brier","auc"]
    arrays=[df,ref[key+metrics].assign(model="Cat")]
    if series=="budget" and extra:
        other=read(HERE/"extra.csv")
        assert len(other)==168 and set(other.chosen)<=set(range(4))
        merged=ref.merge(other,on=key,validate="1:1",suffixes=("","_new"))
        assert len(merged)==168
        np.testing.assert_allclose(merged.loss0,merged.logloss,rtol=0.,atol=1.e-11)
        oof=merged[["oof"+str(j) for j in range(4)]].fillna(1.).to_numpy()
        chosen=np.argmin(oof,axis=1)
        np.testing.assert_array_equal(chosen,merged.chosen)
        np.testing.assert_allclose(merged.selected,
            merged[["loss"+str(j) for j in range(4)]].to_numpy()[np.arange(168),chosen])
        picked=other.rename(columns=dict(selected="logloss",bs_selected="brier",auc_selected="auc"))
        arrays.append(picked[key+metrics].assign(model="CatCV"))
    data=pd.concat(arrays,ignore_index=True)
    bytask=data.groupby(["B","task","model"])[metrics].mean().reset_index()
    effects=[]
    summaries=[]
    tasks=[]
    for B,sub in bytask.groupby("B"):
        z=sub.pivot(index="task",columns="model",values="logloss")
        binary=df[df.B==B].groupby("task").depth.max().eq(7)
        assert not z.isna().any().any()
        for m,g in sub.groupby("model"):
            results=dict(series=series,B=B,model=m,**g[metrics].mean().to_dict(),
                         n_auc=g.auc.notna().sum(),**describe(z[m]-z.Cat))
            summaries.append(results)
        pairs=[("A","Cat"),("A","F"),("A","flat"),("AB","A"),("AC","A"),
               ("ABC","AB"),("ABC","A"),("F","Cat"),("AB","Cat"),("ABC","Cat")]
        if series=="budget":
            pairs+=[("FB","F"),("FC","F"),("FBC","FB"),("FB","Cat"),("A","K2"),
                    ("A","K3"),("A","K6"),("A","K12"),("A","K16"),("A","half"),("A","double")]
            if extra:
                pairs+=[(method,"CatCV") for method in ("A","F","FB","ABC","Cat")]
        for metric in metrics:
            w=sub.pivot(index="task",columns="model",values=metric)
            for left,right in pairs:
                diff=w[left]-w[right]
                row=dict(series=series,B=B,metric=metric,term=left+"-"+right)
                effects.append(dict(**row,subset="all",**describe(diff,higher=metric=="auc")))
                if metric=="logloss":
                    for label,flag in (("nonbinary",~binary),("binary",binary)):
                        if flag.sum()>=2:
                            effects.append(dict(**row,subset=label,**describe(diff.loc[flag])))
        if series=="budget":
            for label,u in {
                "main_A":(z.A+z.AB+z.AC+z.ABC-z.F-z.FB-z.FC-z.FBC)/4,
                "main_B":(z.AB+z.ABC+z.FB+z.FBC-z.A-z.AC-z.F-z.FC)/4,
                "main_C":(z.AC+z.ABC+z.FC+z.FBC-z.A-z.AB-z.F-z.FB)/4,
                "interaction_AB":(z.AB-z.A-z.FB+z.F+z.ABC-z.AC-z.FBC+z.FC)/2,
                "interaction_AC":(z.AC-z.A-z.FC+z.F+z.ABC-z.AB-z.FBC+z.FB)/2,
                "interaction_BC":(z.ABC-z.AB-z.AC+z.A+z.FBC-z.FB-z.FC+z.F)/2,
                "interaction_ABC":z.ABC-z.AB-z.AC+z.A-z.FBC+z.FB+z.FC-z.F,
            }.items():
                effects.append(dict(series=series,B=B,metric="logloss",term=label,
                                    subset="all",**describe(u)))
        tasks.append(z.assign(B=B,series=series,binary=binary,vs_cat=z.A-z.Cat,vs_F=z.A-z.F,
                              vs_flat=z.A-z.flat).reset_index())
    result=pd.concat(tasks,ignore_index=True)
    if series=="sizes":
        for tag in ("vs_cat","vs_F","vs_flat"):
            v=result.pivot(index="task",columns="B",values=tag)
            for low in (64,128):
                effects.append(dict(series=series,B=low,metric="logloss",term=tag+"_minus512",
                                    subset="all",**describe(v[low]-v[512])))
    use=[]
    for (B,name),g in df[~df.fallback.astype(bool)].groupby(["B","model"]):
        fields=["trials","inner","mean_k","root","deep","early","late"]
        use.append(dict(series=series,B=B,model=name,**g[fields].mean().to_dict(),n=len(g),
                   min_rate=g.minimum.sum()/g.reached.sum(),max_rate=g.maximum.sum()/g.reached.sum(),
                   proposals=(g.trials+g.inner).sum(),seconds_median=g.seconds.median(),
                   backtracks=g.backtracks.sum()))
    return summaries,effects,result,use


def simulate():
    df=read(HERE/"sim_runs.csv")
    cat=read(HERE.parent/"direction/sim_cat_runs.csv").rename(columns={
        "world":"task","r":"repeat","std_cal":"logloss","group_std_cal":"group"})
    cols=["task","repeat","p","logloss","group"]
    table=pd.concat([df[cols+["model"]],cat[cols].assign(model="Cat")],ignore_index=True)
    rows=[]
    for (name,p),sub in table.groupby(["task","p"]):
        for metric in ("logloss","group"):
            z=sub.pivot(index="repeat",columns="model",values=metric)
            assert len(z)==32 and not z.isna().any().any()
            for left,right in [("A","F"),("A","flat"),("AB","A"),("AC","A"),("ABC","A")]+(
                    [("A","Cat"),("F","Cat")] if p==12 else []):
                rows.append(dict(task=name,p=p,metric=metric,term=left+"-"+right,
                                 score=z[left].mean(),reference=z[right].mean(),
                                 **describe(z[left]-z[right])))
    save(rows,"sim_effects")


def main():
    a,b,c,d=real("budget")
    e,f,g,h=real("sizes")
    save(a+e,"summary")
    save(b+f,"effects")
    save(pd.concat([c,g],ignore_index=True),"tasks")
    save(d+h,"costs")
    simulate()


if __name__=="__main__":
    main()
