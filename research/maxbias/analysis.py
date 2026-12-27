"""Task-paired inference for study 061. Do not select or refit models here."""
from itertools import product
import argparse
import numpy as np
import pandas as pd
from scipy.stats import t
from study import HERE, KEY, read, OWN, OTHER, metadata, jobs

METRICS=["loss","raw_loss","brier","auc","raw_brier","raw_auc"]
OLD=HERE.parent/"budget"
GROUP=["panel","B","task"]


def exact_sign(x):
    """Two-sided sign flips of the paired task mean under sign symmetry."""
    x=np.asarray(x,float)
    if len(x)>12:
        return np.nan
    signs=np.array(list(product((-1,1),repeat=len(x))))
    return np.mean(np.abs(signs@x)>=abs(x.sum())-1.e-12)


def describe(diff, higher=False):
    x=np.asarray(diff.dropna(),float)
    n=len(x)
    assert n>=2
    z=x.mean()
    se=x.std(ddof=1)/np.sqrt(n)
    q=t.ppf(.975,n-1)*se
    c=t.ppf(.9875,n-1)*se
    u=-x if higher else x
    loo=(x.sum()-x)/(n-1.)
    return dict(n=n,delta=z,low=z-q,high=z+q,low975=z-c,high975=z+c,
                median=np.median(x),wins=sum(u<-1.e-12),ties=sum(abs(u)<=1.e-12),
                harm=sum(u>.01),loo_min=loo.min(),loo_max=loo.max(),p_flip=exact_sign(x))


def pair_check(data,expected,methods):
    m=expected.merge(pd.DataFrame({"model":sorted(methods)}),how="cross")
    cols=list(m)
    order=KEY+["model"]
    assert not data.duplicated(order).any()
    pd.testing.assert_frame_equal(data[cols].sort_values(order).reset_index(drop=True),
                                  m.sort_values(order).reset_index(drop=True),check_dtype=False)


def archived(dev):
    old=read(OLD/"budget_runs.csv").query("model=='FB'")
    cols=["task","repeat","B","p","seed","train_hash","test_hash","fold_hash","fallback"]
    matched=dev.query("model=='FB'").merge(old,on=cols,validate="1:1",suffixes=("","_060"))
    assert len(matched)==168
    for new,col in [("loss","logloss"),("raw_loss","raw"),("brier","brier_060"),
                    ("auc","auc_060"),("trials","trials_060"),("inner","inner_060")]:
        np.testing.assert_allclose(matched[new],matched[col],rtol=0.,atol=1.e-11,equal_nan=True)
    records=[]
    for f,name,fields in (("cat","Cat",["std_cal","std_full","bs_std_cal","auc_std_cal",
                                      "bs_std_full","auc_std_full"]),
                          ("extra","CatCV",["selected","raw","bs_selected","auc_selected"])):
        ref=read(OLD/(f+".csv")).rename(columns={"n_features":"p"})
        joined=dev[dev.model=="FB"][cols].merge(ref,on=cols,validate="1:1")
        assert len(joined)==168
        joined=joined.rename(columns=dict(zip(fields,METRICS)))
        records.append(joined[["task","repeat","B"]+METRICS[:len(fields)]].assign(panel="dev",model=name))
    return records


def collect():
    frames=[]
    keep=KEY+["model"]
    for batch in ("new","development","competitors","pfn"):
        data=read(HERE/(batch+".csv"))
        expected=pd.DataFrame([metadata(j) for j in jobs(batch)])
        assert len(expected)==(168 if batch=="development" else 144)
        pair_check(data,expected,dict(competitors=OTHER,pfn={"TabPFN"}).get(batch,OWN))
        cols=METRICS if batch!="pfn" else [s for s in METRICS if s.startswith("raw_")]
        assert np.isfinite(data[[k for k in cols if not k.endswith("auc")]]).all().all()
        assert data.raw_brier.between(0.,1.).all()
        if batch=="development":
            frames+=archived(data)
        frames.append(data[keep+cols])
    return pd.concat(frames,ignore_index=True)


def results():
    all_data=collect()
    tasks=all_data.groupby(GROUP+["model"],as_index=False)[METRICS].mean()
    means=[]; effects=[]; gates=[]
    for (panel,n),g in tasks.groupby(["panel","B"]):
        keys=dict(panel=panel,B=n)
        for name,f in g.groupby("model"):
            means.append(dict(**keys,model=name,n=len(f),**f[METRICS].mean().to_dict()))
        for metric in METRICS:
            z=g.pivot(index="task",columns="model",values=metric)
            assert len(z)==(12 if panel=="new" else 42)
            pairs=[("Max",r) for r in ("FB","CatCV","Cat","Gate","Shuffle","LGB","ET","TabPFN")]
            pairs+=[("Gate","FB"),("Shuffle","FB"),("Max3","FB3"),("Max","Max3"),("FB","FB3")]
            if panel=="new":
                pairs+=[("CatCV","TabPFN"),("CatCV","Cat"),("FB","CatCV")]
            for a,b in pairs:
                if a not in z or b not in z:
                    continue
                x=z[a]-z[b]
                if not x.notna().any():
                    continue
                primary=panel=="new" and n==128 and metric=="loss" and a=="Max" and b in ("FB","CatCV")
                term=a+"-"+b
                r=describe(x,metric.endswith("auc"))
                effects.append(dict(**keys,metric=metric,term=term,subset="all",primary=primary,**r))
                if primary:
                    gates.append(dict(term=term,delta=r["delta"],high975=r["high975"],harm=r["harm"],
                                      magnitude=r["delta"]<=-.003,bound=r["high975"]<0,
                                      tails=r["harm"]<=1))
                if metric in ("loss","raw_loss") and term in ("Max-FB","Max-CatCV","Max-Gate","Max-Shuffle"):
                    exclusions={"without_binary":["ljubljana"],"without_balance":["balance"],
                                "without_beans_raisins":["drybean","raisin"]} if panel=="new" else {
                                    "without_binary":["chess","mushroom","tictactoe","votes"]}
                    for label,excluded in exclusions.items():
                        effects.append(dict(**keys,metric=metric,term=term,subset=label,
                                            primary=False,**describe(x.drop(excluded))))
        for a,b in (("Max","FB"),("Max","CatCV"),("Max","Gate"),("Max","Shuffle")):
            z=g.pivot(index="task",columns="model",values="loss")
            v=g.pivot(index="task",columns="model",values="raw_loss")
            impact=(z[a]-z[b])-(v[a]-v[b])
            effects.append(dict(**keys,metric="change_after_calibration",term=a+"-"+b,subset="all",
                                primary=False,**describe(impact)))
    gates=pd.DataFrame(gates)
    assert len(gates)==2
    gates["passes"]=gates[["magnitude","bound","tails"]].all(axis=1)
    return dict(tasks=tasks,summary=pd.DataFrame(means),effects=pd.DataFrame(effects),gates=gates)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    for name,table in results().items():
        path=HERE/(name+".csv")
        if args.check:
            pd.testing.assert_frame_equal(table,read(path),check_dtype=False,check_exact=False,
                                          rtol=1.e-11,atol=1.e-13)
        else:
            table.to_csv(path,index=False,lineterminator="\n")
        print(name,len(table))
        if name=="gates":
            print(table.to_string(index=False))
