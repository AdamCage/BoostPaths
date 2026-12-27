"""Plots for README. Read only saved experimental summaries."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
from summarize import ROOT,read

INK="#142b42"
SLATE="#475e70"
TEAL="#00766c"
RED="#b54223"
BLUE="#2666aa"
RULE="#d8e2e8"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":INK,
    "xtick.color":SLATE,"ytick.color":INK,"axes.labelcolor":SLATE,"axes.titlecolor":INK,
    "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
    "axes.spines.bottom":False,"xtick.major.size":0,"ytick.major.size":0})


def decimal(x,n=3,sign=False):
    if not x:
        return "0"
    return format(x,("+" if sign else "")+f".{n}f").replace("-", "−").replace(".",",")


def style(ax, limits,ticks):
    ax.set_xlim(limits)
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,i: decimal(x)))
    ax.tick_params(axis="x",pad=9,labelsize=10)
    ax.tick_params(axis="y",pad=11)
    ax.grid(axis="x",color=RULE,lw=.8)
    ax.set_axisbelow(True)
    ax.axvline(0,color=SLATE,lw=1.15,zorder=1)


def forest(ax, rows):
    ax.set_ylim(len(rows)-.6,-.4)
    for i,(_,r) in enumerate(rows):
        color=RED if r.low>0 else TEAL if r.high<0 else SLATE
        ax.plot([r.low,r.high],[i,i],color=color,lw=2.2,solid_capstyle="round")
        ax.scatter(r.delta,i,s=68,linewidths=1.3,edgecolors="white",color=color,zorder=3)
        ax.text(1.02,i,decimal(r.delta,4,True),transform=ax.get_yaxis_transform(),
                va="center",color=color,fontsize=11,fontweight="bold")
    ax.set_yticks(range(len(rows)),[l for l,_ in rows])


def report():
    r=read("real_effects").query('metric=="logloss"')
    main=r.query('series=="base"').set_index(["left","right"])
    sizes=r.query('series=="sizes" and left=="cal_direction" and right=="std_cal"')
    sim=read("sim_effects").query('metric=="expected" and world=="mean" and B==128 and p==12')
    s=sim.set_index(["left","right"])
    matched=read("rms_effects").set_index(["left","right"])
    fig=plt.figure(figsize=(13.8,8.5))
    def txt(x,y,t,size=12,c=INK,w="normal"):
        fig.text(x,y,t,fontsize=size,color=c,fontweight=w,va="center")
    txt(.045,.941,"DirectionBoost уступил калиброванному CatBoost",23,w="bold")
    txt(.045,.886,"Разность Log Loss относительно указанного соперника. Слева от нуля лучше DirectionBoost. Линии показывают 95% интервалы.",11,SLATE)
    txt(.045,.807,"A    42 задачи разработки  ·  128 меток",14,w="bold")
    txt(.595,.807,"Б    22 задачи  ·  разные бюджеты",14,w="bold")
    txt(.045,.763,"Все модели прошли одинаковую калибровку",10.5,SLATE)
    txt(.595,.763,"Обе модели откалиброваны, соперник — CatBoost",10.5,SLATE)
    a=fig.add_axes([.210,.488,.249,.240])
    style(a,(-.005,.047),[0,.01,.02,.03,.04])
    forest(a,[("CatBoost",main.loc["cal_direction","std_cal"]),
              ("Без штрафа",main.loc["cal_direction","cal_zero"]),
              ("С той же нормой шага",matched.loc["cal_direction","cal_rms"]),
              ("Обе версии с поиском¹",main.loc["cal_tuned_direction","cal_tuned_zero"])])
    b=fig.add_axes([.676,.488,.227,.240])
    style(b,(-.003,.12),[0,.03,.06,.09,.12])
    forest(b,[(str(int(v.B))+" меток",v) for _,v in sizes.iterrows()])
    txt(.045,.37,"В    Симуляции  ·  128 меток, 12 признаков",14,w="bold")
    txt(.595,.37,"Как читать результат",14,w="bold")
    c=fig.add_axes([.210,.142,.249,.19])
    style(c,(-.008,.013),[-.005,0,.005,.01])
    forest(c,[("Без штрафа, до²",s.loc["direction","zero"]),
              ("Без штрафа, после²",s.loc["cal_direction","cal_zero"]),
              ("CatBoost, после²",s.loc["cal_direction","std_cal"])])
    txt(.595,.299,"4 из 42",22,RED,"bold")
    txt(.595,.249,"задач выиграны у CatBoost. На 26 задачах",11)
    txt(.595,.212,"добавочная потеря превысила 0,01.",11)
    txt(.595,.149,"После калибровки разница с контролем той же",11)
    txt(.595,.112,"нормы шага близка к нулю.",11)
    txt(.045,.047,"¹ Сравнение двух вариантов DirectionBoost с поиском по одной сетке.     ² До или после калибровки обеих сторон.     Шкалы панелей различаются.",9.5,SLATE)
    fig.savefig(ROOT/"findings.png",dpi=136)
    plt.close(fig)


def by_task():
    s=read("tasks").query('series=="base"').copy()
    s["delta"]=s.cal_direction-s.std_cal
    s["penalty"]=s.cal_direction-s.cal_zero
    s=s.sort_values("delta")
    fig=plt.figure(figsize=(12.7,13.8))
    fig.text(.05,.95,"На каких задачах теряется точность",fontsize=22,weight="bold")
    fig.text(.05,.914,"128 меток, среднее по 8 разбиениям. Во всех трёх моделях применена калибровка.",color=SLATE,fontsize=12)
    labs=["Против CatBoost","Против версии без штрафа"]
    for j,k in enumerate(["delta","penalty"]):
        x=.192+.446*j
        ax=fig.add_axes([x,.088,.302,.76])
        fig.text(x,.868,labs[j],fontsize=14,weight="bold")
        if j==0:
            style(ax,(-.018,.224),[0,.05,.1,.15,.2])
        else:
            style(ax,(-.016,.036),[-.01,0,.01,.02,.03])
        ax.set_ylim(len(s)-.4,-.6)
        for i,r in enumerate(s.itertuples()):
            if i%2==0:
                ax.axhspan(i-.5,i+.5,color="#f1f5f8",zorder=-1)
            v=getattr(r,k)
            c=RED if v>0 else TEAL
            ax.plot([0,v],[i,i],color=c,lw=1.6)
            ax.scatter(v,i,s=23,c=c,zorder=3)
            ax.text(1.03,i,decimal(v,4,True),transform=ax.get_yaxis_transform(),
                    color=c,va="center",fontsize=9.6)
        labels=[r.task+(" *" if r.kind=="uci-constructed" else "") for r in s.itertuples()]
        ax.set_yticks(np.arange(len(s)),labels if j==0 else [""]*len(s))
        ax.tick_params(axis="y",labelsize=10.4)
    fig.text(.05,.028,"Разность Log Loss. Отрицательные значения означают преимущество DirectionBoost. Звёздочкой отмечены сконструированные задачи.",fontsize=10,color=SLATE)
    fig.savefig(ROOT/"by_task.png",dpi=125)
    plt.close(fig)


if __name__=="__main__":
    report()
    by_task()
