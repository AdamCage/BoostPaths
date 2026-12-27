"""Post hoc diagnostics of the selected binary rule. No refitting or re-selection."""
import argparse
import numpy as np
import pandas as pd
from scipy.stats import t
from pathlib import Path

HERE=Path(__file__).parent.resolve()


def interval(v):
    x=np.asarray(v,float)
    n=len(x)
    mean=x.mean()
    w=x.std(ddof=1)*t.ppf(.975,n-1)/np.sqrt(n)
    loo=(x.sum()-x)/(n-1)
    return dict(n=n,delta=mean,low=mean-w,high=mean+w,wins=int(sum(x< -1.e-12)),
                harm01=int(sum(x>.01)),loo_min=loo.min(),loo_max=loo.max())


def compare(tasks):
    """Check if the change in loss is only present on binary / constructed tables."""
    s=tasks[tasks.series=="sizes"].copy()
    assert s.groupby("task").binary.nunique().max()==1
    for name,g in [("all",s),("numeric",s[s.binary==0]),("observed",s[s.kind=="uci-observed"]),
                   ("no_fallback",s[~s.task.isin(s[s.fallback>0].task)])]:
        for tag in ["adapt_base","base"]:
            for metric,delta in [("raw",g[tag]-g.std_full),("cal",g["cal_"+tag]-g.std_cal)]:
                w=g.assign(diff=delta).pivot(index="task",columns="B",values="diff")
                assert not w.isna().any().any()
                for size in [64,128,256,512]:
                    yield dict(subset=name,model=tag,metric=metric,contrast=str(size),**interval(w[size]))
                for size in [64,128]:
                    yield dict(subset=name,model=tag,metric=metric,contrast=f"{size}-512",
                               **interval(w[size]-w[512]))


def persistence(tasks):
    a=tasks[tasks.series=="base"].set_index("task")
    b=tasks[tasks.series=="fresh"].set_index("task")
    assert a.index.equals(b.index)
    assert a.binary.equals(b.binary) and len(a)==42
    f=pd.DataFrame(dict(task=b.index,binary=b.binary,kind=b.kind,
         development=a.delta_adapt,fresh=b.delta_adapt,change=b.delta_adapt-a.delta_adapt,
         fresh_single=b.cal_one_base-b.std_cal,
         ensemble=b.cal_base-b.cal_one_base,
         binary_rule=b.cal_adapt_base-b.cal_base,
         raw=b.adapt_base-b.std_full,
         calibration=(b.cal_adapt_base-b.adapt_base)-(b.std_cal-b.std_full),
         penalty=b.delta_adapt_angle))
    np.testing.assert_allclose(f.fresh,f.fresh_single+f.ensemble+f.binary_rule,rtol=0.,atol=1.e-13)
    np.testing.assert_allclose(f.fresh,f.raw+f.calibration,rtol=0.,atol=1.e-13)
    return f.reset_index(drop=True).sort_values("fresh").reset_index(drop=True)


def summarize(tasks):
    for series,s in tasks[tasks.series!="sizes"].groupby("series"):
        for subset,g in [("all",s),("observed",s[s.kind=="uci-observed"]),
                         ("numeric",s[s.binary==0]),("binary",s[s.binary==1])]:
            for name,col in [("single",g.cal_one_base-g.std_cal),
                             ("ensemble",g.cal_base-g.cal_one_base),
                             ("binary_rule",g.cal_adapt_base-g.cal_base),
                             ("adaptive",g.cal_adapt_base-g.std_cal),
                             ("raw",g.adapt_base-g.std_full),
                             ("calibration",(g.cal_adapt_base-g.adapt_base)-(g.std_cal-g.std_full)),
                             ("penalty",g.cal_adapt_angle-g.cal_adapt_base)]:
                yield dict(series=series,subset=subset,term=name,**interval(col))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    tasks=pd.read_csv(HERE/"tasks.csv")
    f=persistence(tasks)
    s=pd.DataFrame(compare(tasks))
    t0=pd.DataFrame(summarize(tasks))
    for name,table in [("persistence",f),("size_checks",s),("sources",t0)]:
        path=HERE/(name+".csv")
        if args.verify:
            pd.testing.assert_frame_equal(table,pd.read_csv(path),atol=1.e-12,rtol=0.,check_dtype=False)
        else:
            table.to_csv(path,index=False,lineterminator="\n")
    print("Both improve",((f.development<0)&(f.fresh<0)).sum(),"Both lose",
          ((f.development>0)&(f.fresh>0)).sum(),"Both harmed",
          ((f.development>.01)&(f.fresh>.01)).sum())
    print(t0.query("subset=='all' and series=='fresh'").round(6).to_string(index=False))
    print(s.query("model=='adapt_base' and metric=='cal' and contrast=='128-512'").round(6).to_string(index=False))


if __name__=="__main__":
    main()
