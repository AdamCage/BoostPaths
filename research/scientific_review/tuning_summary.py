"""Rebuild paired tuning summaries and figure from the two sets of saved runs."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
METRICS = ["logloss", "brier", "auc"]
KEY = ["panel","task","repeat","budget","method"]
PAIRS = ["lgb", "path", "zero", "shuffle", "cat", "xgb"]
STEPS = np.array([5,10,20,40,80,160])


def read():
    a = pd.read_csv(ROOT / "pilot_runs.csv")
    a = a.loc[(a.policy=="cv") & (a.method.isin(PAIRS))].copy()
    b = pd.read_csv(ROOT / "tuning_runs.csv")
    assert len(b)==len(a)==(42+22)*6*6
    for df in [a,b]:
        assert not df.duplicated(KEY).any() and set(df.method)==set(PAIRS)
        assert np.isfinite(df[METRICS].values).all()
        assert (df.groupby(KEY[:-1]).size()==6).all()
    cols = ["split_seed", "n_test", "positives"]
    pd.testing.assert_frame_equal(a.set_index(KEY)[cols].sort_index(),
                                  b.set_index(KEY)[cols].sort_index())
    common = a.merge(b, on=KEY, suffixes=("_a","_b"),validate="1:1")
    grid = np.stack([np.fromstring(s, sep=" ") for s in common.cv_grid])
    assert grid.shape==(len(common),24) and np.isfinite(grid).all()
    assert np.array_equal(grid.argmin(axis=1)//6, common.profile)
    assert np.array_equal(STEPS[grid.argmin(axis=1)%6], common.trees)
    np.testing.assert_allclose(grid.min(axis=1), common.cv_loss_b, atol=1e-12,rtol=0.)
    # Original profile predictions common to both grids for 10/20/40/80.
    same_cv = common.param.isin([10,20,40,80])
    indices = np.searchsorted(STEPS, common.param)
    cv_check = grid[np.arange(len(grid)),indices]
    np.testing.assert_allclose(cv_check[same_cv], common.cv_loss_a[same_cv],atol=2e-7,rtol=0.)
    same = (common.param==common.trees)&(common.profile==0)
    for metric in METRICS:
        np.testing.assert_allclose(common.loc[same,metric+"_a"],common.loc[same,metric+"_b"],
                                   atol=2e-7,rtol=0.)
    print("Matching CV and final selections checked", same_cv.sum(), same.sum())
    print(b.groupby(["budget","method"]).trees.agg(["mean",lambda x:(x==160).mean()]))
    return b


def summarize(b, target="path"):
    ref = (b[b.method.isin(["lgb","cat","xgb"])].copy()
           .assign(priority=lambda z: z.method.map({"lgb":0,"cat":1,"xgb":2}))
           .sort_values(["cv_loss","priority"], kind="stable").drop_duplicates(KEY[:-1]))
    ref["method"] = "selector"
    df = pd.concat([b,ref])
    tasks = df.groupby(["panel","task","budget","method"])[METRICS].mean().reset_index()
    if target=="path":
        tasks.to_csv(ROOT/"tuning_tasks.csv", index=False, lineterminator="\n")
    wide = tasks.pivot(index=["panel","task","budget"],columns="method",values=METRICS)
    out = []
    for label in ("128","512","128_common","128_minus_512"):
        rows = wide.xs(int(label.split("_")[0]), level="budget")
        if "_" in label:
            big = wide.xs(512, level="budget")
            rows = rows.loc[big.index]
            if label == "128_minus_512":
                rows = rows-big
        for panel in ("all", 28, 33):
            sub = rows if panel=="all" else rows.loc[[panel]]
            rng = np.random.default_rng(8541931)
            blocks = sub.groupby(level=0).indices.values()
            ix = np.hstack([rng.choice(v, size=(20000,len(v))) for v in blocks])
            for m in [*PAIRS,"selector"]:
                if m==target:
                    continue
                path, ctl = (sub.xs(s,level=1,axis=1) for s in [target,m])
                diff = path-ctl
                d = diff.logloss.values
                loo = (d.sum()-d)/(len(d)-1)
                lo,hi = np.quantile(d[ix].mean(axis=1), [.025,.975])
                out.append(dict(budget=label,panel=panel,vs=m,tasks=len(d),
                                path_loss=path.logloss.mean(),other_loss=ctl.logloss.mean(),
                                mean=d.mean(),median=np.median(d),sd=d.std(ddof=1),
                                wins=(d<0).sum(),ties=(d==0).sum(),lo=lo,hi=hi,
                                loo_min=loo.min(),loo_max=loo.max(),
                                d_brier=diff.brier.mean(),d_auc=diff.auc.mean()))
    result = pd.DataFrame(out)
    if target=="path":
        result.to_csv(ROOT/"tuning_summary.csv",index=False,lineterminator="\n")
    else:
        result.rename(columns={"path_loss": target+"_loss"}).to_csv(
            ROOT/f"tuning_{target}.csv",index=False,lineterminator="\n")
    return result


def figure(tuned):
    first = pd.read_csv(ROOT/"pilot_summary.csv").query("policy=='cv'")
    names = {"lgb":"LightGBM","zero":"Нулевая история","shuffle":"Перестановка",
             "xgb":"XGBoost","selector":"Выбор из трёх"}
    colors = ["#15698A","#AF461D"]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":"#173449",
                         "axes.labelcolor":"#173449","xtick.color":"#425C69","ytick.color":"#173449"})
    fig,axes = plt.subplots(1,2,figsize=(12,5.7),sharey=True)
    for ax,b,n in zip(axes,["128","512"],[42,22]):
        ax.axvline(0,color="#455A64",lw=1.2)
        ax.set_title(f"{b} меток  ·  {n} задачи",fontweight="bold",pad=16)
        for df,offset,c,legend in zip([first,tuned],[.14,-.14],colors,["5 длин","4 профиля × 6 длин"]):
            sub = df.loc[(df.panel=="all")&(df.budget==b)].set_index("vs").loc[list(names)]
            x,lo,hi = (sub[s].values*1000 for s in ["mean","lo","hi"])
            ax.errorbar(x,np.arange(len(x))[::-1]+offset,xerr=[x-lo,hi-x],fmt="o",capsize=3,
                        color=c,ms=6,elinewidth=1.8,label=legend)
        ax.set_yticks(range(len(names)),list(names.values())[::-1])
        ax.tick_params(length=0,pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="x",c="#dce8ee",lw=.8)
        ax.set_ylim(-.5,len(names)-.5)
        for s in ax.spines.values():
            s.set_visible(False)
    lim = max(max(abs(x) for x in ax.get_xlim()) for ax in axes)
    for ax in axes:
        ax.set_xlim(-lim,lim)
    fig.subplots_adjust(left=.18,right=.97,bottom=.22,top=.75,wspace=.10)
    fig.text(.04,.925,"Как подбор параметров меняет оценку штрафа",fontsize=18,fontweight="bold")
    fig.text(.04,.855,"Разность Log Loss × 1 000, штраф минус соперник. Левее нуля лучше результат штрафа.",fontsize=11.5)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=2,frameon=False,bbox_to_anchor=(.56,.075))
    fig.text(.04,.035,"Отрезки показывают 95% интервалы перевыборки задач внутри двух панелей UCI. Панели уже изучались.",fontsize=10,color="#455A64")
    fig.savefig(ROOT/"pilot.png",dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    runs = read()
    figure(summarize(runs))
    summarize(runs, "shuffle")
