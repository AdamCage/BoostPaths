"""Post hoc ordinary randomization controls and shuffle re-draw on the same splits."""
import numpy as np
import pandas as pd
from tuning_summary import KEY, METRICS, ROOT, STEPS

controls = ["shuffle2","feature","bag","extra","smooth","cat_random"]
a = pd.read_csv(ROOT/"tuning_runs.csv")
b = pd.read_csv(ROOT/"random_runs.csv")
assert len(b)==len(a)==2304 and set(b.method)==set(controls)
assert not b.duplicated(KEY).any() and (b.groupby(KEY[:-1]).size()==6).all()
assert np.isfinite(b[METRICS].values).all()
cols = ["split_seed","n_test","positives"]
reference = a[a.method=="lgb"].set_index(KEY[:-1])[cols].sort_index()
for method in controls:
    pd.testing.assert_frame_equal(reference,b[b.method==method].set_index(KEY[:-1])[cols].sort_index())
grid = np.stack([np.fromstring(s,sep=" ") for s in b.cv_grid])
assert grid.shape==(len(b),24) and np.isfinite(grid).all()
assert np.array_equal(grid.argmin(axis=1)//6,b.profile)
assert np.array_equal(STEPS[grid.argmin(axis=1)%6],b.trees)
np.testing.assert_allclose(grid.min(axis=1), b.cv_loss,rtol=0.,atol=1e-12)

raw = pd.concat([a,b])
tasks = raw.groupby(["panel","task","budget","method"])[METRICS].mean().reset_index()
w = tasks.pivot(index=["panel","task","budget"],columns="method",values=METRICS)
rows = []
for budget in ("128","512","128_common","128_minus_512"):
    wide = w.xs(int(budget.split("_")[0]), level="budget")
    if "_" in budget:
        large = w.xs(512, level="budget")
        wide = wide.loc[large.index]
        if budget=="128_minus_512":
            wide = wide-large
    for panel in ("all", 28, 33):
        group = wide if panel=="all" else wide.loc[[panel]]
        rng = np.random.default_rng(8541931)
        ix = np.hstack([rng.choice(v,size=(20000,len(v))) for v in group.groupby(level=0).indices.values()])
        for method in ["shuffle","shuffle2","path"]:
            for ctrl in ["lgb",*controls]:
                if ctrl==method:
                    continue
                x,y = (group.xs(s,level=1,axis=1) for s in (method,ctrl))
                delta = x-y
                d = delta.logloss.values
                lo,hi = np.quantile(d[ix].mean(axis=1),[.025,.975])
                rows.append(dict(budget=budget,panel=panel,method=method,vs=ctrl,tasks=len(d),
                                 method_loss=x.logloss.mean(),other_loss=y.logloss.mean(),
                                 mean=d.mean(),median=np.median(d),sd=d.std(ddof=1),
                                 wins=(d<0).sum(),ties=(d==0).sum(),lo=lo,hi=hi,
                                 d_brier=delta.brier.mean(),d_auc=delta.auc.mean()))
df = pd.DataFrame(rows)
df.to_csv(ROOT/"random_summary.csv",index=False,lineterminator="\n")
print(df.loc[(df.panel=="all") & df.budget.isin(["128","512"]) & (df.method=="shuffle")].round(6).to_string(index=False))

# Same comparator on both panels. Each horizontal interval reuses whole tasks.
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,2,figsize=(12.5,5.7),sharey=True)
names={"lgb":"LightGBM","smooth":"Сглаживание","feature":"Подвыборка признаков",
       "bag":"Подвыборка строк","extra":"Случайные пороги","cat_random":"CatBoost со случайностью"}
for ax,(method,title,color) in zip(axes,[("path","История строки","#135576"),
                                        ("shuffle","Перестановка","#a83f15")]):
    sub=df.loc[(df.budget=="128") & (df.panel=="all") & (df.method==method)].set_index("vs").loc[list(names)]
    x,lo,hi=(sub[s].values*1000 for s in ["mean","lo","hi"])
    ax.axvline(0,color="#697b84",lw=1.1)
    ax.errorbar(x,np.arange(len(x))[::-1],xerr=[x-lo,hi-x],fmt="o",capsize=3,
                color=color,ms=6.5,elinewidth=1.95)
    ax.set_yticks(range(len(names)),list(names.values())[::-1])
    ax.set_title(title,pad=14,fontsize=13.5,color=color,fontweight="bold")
    ax.tick_params(length=0,pad=8,colors="#173449",labelsize=11)
    ax.set_axisbelow(True)
    ax.grid(axis="x",c="#dce8ee",lw=.8)
    ax.set_xlim(-8.5,17.5)
    ax.set_xticks([-8,-4,0,4,8,12,16])
    ax.set_ylim(-.5,len(names)-.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
fig.subplots_adjust(left=.25,right=.97,bottom=.18,top=.72,wspace=.10)
fig.text(.04,.915,"128 меток на задачу. Сравнение со штатными настройками",fontsize=17,fontweight="bold",color="#173449")
fig.text(.04,.845,"Разность Log Loss × 1 000. Слева от нуля лучше метод проекта, справа — соперник из строки.",fontsize=11.5,color="#173449")
fig.text(.04,.056,"42 задачи UCI, 6 разбиений, 24 варианта на метод. Отрезки показывают 95% интервалы перевыборки задач.",fontsize=10,color="#455A64")
fig.savefig(ROOT/"controls.png",dpi=154)
plt.close(fig)
