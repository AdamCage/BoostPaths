"""Two figures from paired task-level estimates and the factorial experiment."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
BLUE="#254e82"
GREEN="#007465"
CHARCOAL="#172c3c"
GRAY="#506579"
ORANGE="#b64a27"
GRID="#d7e1e9"

plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":CHARCOAL,
                    "axes.labelcolor":GRAY,"axes.spines.top":False,"axes.spines.right":False,
                    "axes.spines.left":False,"axes.spines.bottom":False,"xtick.color":GRAY,
                    "ytick.color":CHARCOAL,"xtick.major.size":0,"ytick.major.size":0})


def fmt(x,sign=True,n=4):
    return "0" if x==0 else format(x,("+" if sign else "")+f".{n}f").replace("-", "−").replace(".",",")


def text(fig,x,y,s,sz=11,c=CHARCOAL,bold=False):
    fig.text(x,y,s,va="center",fontsize=sz,color=c,fontweight="bold" if bold else "normal")


def init(ax,lim,ticks):
    ax.set_xlim(lim)
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:fmt(x,False,3)))
    ax.tick_params(axis="x",pad=9,labelsize=10)
    ax.tick_params(axis="y",pad=9)
    ax.grid(axis="x",color=GRID,lw=.8)
    ax.set_axisbelow(True)
    ax.axvline(0,color=GRAY,lw=1.1,zorder=1)


def forest(ax,rows,lim,ticks):
    init(ax,lim,ticks)
    ax.set_ylim(len(rows)-.6,-.4)
    for i,(_,r) in enumerate(rows):
        color=GREEN if r.high<0 else ORANGE if r.low>0 else BLUE
        ax.plot([r.low,r.high],[i,i],color=color,lw=2.1,solid_capstyle="round")
        ax.scatter(r.delta,i,s=68,linewidths=1.2,edgecolors="white",color=color,zorder=3)
        ax.text(1.03,i,fmt(r.delta),transform=ax.get_yaxis_transform(),va="center",
                color=color,fontsize=11,fontweight="bold")
    ax.set_yticks(range(len(rows)),[l for l,_ in rows])


def overview():
    e=pd.read_csv(HERE/"effects.csv").query('metric=="logloss"')
    fresh=e.query('subset=="fresh"').set_index(["left","right"])
    sizes=e.query('subset=="sizes" and left=="cal_adapt_base" and right=="std_cal"').sort_values("B")
    factorial=pd.read_csv(HERE/"factorial_effects.csv").query(
        'kind=="shapley" and metric=="cal"').rename(columns={"lo":"low","hi":"high"}).set_index("label")
    fig=plt.figure(figsize=(14.5,9.3))
    text(fig,.04,.94,"На 128 метках новая база приблизилась к CatBoost",23,bold=True)
    text(fig,.04,.89,"Разность Log Loss после калибровки. Отрицательные значения означают улучшение. Линии показывают парные 95% интервалы.",11,GRAY)
    text(fig,.04,.807,"А    Что помогло прежнему бустингу",14,bold=True)
    text(fig,.04,.765,"Вклад по Шепли в переход между двумя профилями на 42 задачах",10,GRAY)
    a=fig.add_axes([.174,.507,.237,.206])
    forest(a,[(l,factorial.loc[k]) for k,l in [("S","Случайные пороги"),("L","256 деревьев"),
            ("H","Шаг Ньютона"),("D","Глубина 6")]],(-.020,.008),[-.02,-.01,0,.005])
    text(fig,.536,.807,"Б    Сравнение с CatBoost на новых разбиениях",14,bold=True)
    text(fig,.536,.765,"42 задачи, по 4 повтора. В новых моделях усреднены три траектории.",10,GRAY)
    b=fig.add_axes([.684,.507,.222,.206])
    forest(b,[(n,fresh.loc[(key,"std_cal")]) for key,n in [("cal_old","Прежняя база"),
           ("cal_base","Глубина 3"),("cal_adapt_base","С выбором глубины"),
           ("cal_adapt_angle","Выбор + штраф¹")]],(-.011,.043),[-.01,0,.01,.02,.03,.04])
    text(fig,.04,.388,"В    Разрыв с CatBoost по числу меток",14,bold=True)
    text(fig,.04,.346,"С выбором глубины без штрафа, 22 задачи, общий Test внутри повтора",10,GRAY)
    c=fig.add_axes([.174,.108,.237,.195])
    forest(c,[(f"{int(r.B)} меток",r) for r in sizes.itertuples()],(-.015,.022),[-.01,0,.01,.02])
    text(fig,.536,.388,"Г    Что добавил направленный штраф",14,bold=True)
    text(fig,.536,.346,"Те же 168 разбиений, что в Б. В третьей строке переставлены направления.",10,GRAY)
    d=fig.add_axes([.684,.108,.222,.195])
    labels=[("Обычный штраф","cal_penalty","cal_base"),("С той же нормой¹","cal_angle","cal_base"),
            ("Против перестановки¹","cal_angle","cal_shuffle"),
            ("С выбором глубины¹","cal_adapt_angle","cal_adapt_base")]
    forest(d,[(lab,fresh.loc[(k,ref)]) for lab,k,ref in labels],(-.0016,.0057),[-.001,0,.002,.004])
    text(fig,.04,.024,"¹ Сохранена норма поправок на обучении по каждому дереву каждой траектории. В панелях разные шкалы. Все источники уже использовались в разработке.",9.5,GRAY)
    fig.savefig(HERE/"findings.png",dpi=132)
    plt.close(fig)


def transfer():
    f=pd.read_csv(HERE/"persistence.csv").sort_values("fresh")
    fig=plt.figure(figsize=(13,13.6))
    text(fig,.05,.956,"Где сохранился выигрыш на новых разбиениях",21,bold=True)
    text(fig,.05,.916,"Разность Log Loss у модели с выбором глубины и CatBoost при 128 метках. В обоих столбцах применена калибровка.",11,GRAY)
    for j,k in enumerate(["development","fresh"]):
        left=.18+.435*j
        text(fig,left,.87,["Исходные 8 разбиений","Новые 4 разбиения"][j],14,bold=True)
        ax=fig.add_axes([left,.090,.29,.764])
        lim=.052
        init(ax,(-lim,lim),[-.04,-.02,0,.02,.04])
        ax.set_ylim(len(f)-.4,-.6)
        ax.axvline(.01,color=ORANGE,ls="--",lw=.8,zorder=1)
        for i,r in enumerate(f.itertuples()):
            if i%2==0:
                ax.axhspan(i-.5,i+.5,color="#f2f6f9",zorder=-1)
            v=getattr(r,k)
            assert abs(v)<lim
            color=GREEN if v<0 else ORANGE if v>.01 else GRAY
            ax.plot([0,v],[i,i],color=color,lw=1.5)
            ax.scatter(v,i,c=color,s=23,marker="D" if r.binary else "o",zorder=3)
            ax.text(1.03,i,fmt(v),transform=ax.get_yaxis_transform(),va="center",color=color,fontsize=9.6)
        ax.set_yticks(np.arange(len(f)),[r.task if j==0 else "" for r in f.itertuples()])
        ax.tick_params(axis="y",labelsize=10.4)
    text(fig,.05,.03,"Зелёный — выигрыш, оранжевый — ухудшение больше 0,01. Ромбы обозначают полностью бинарные таблицы. Порядок задан правым столбцом.",10,GRAY)
    fig.savefig(HERE/"tasks.png",dpi=119)
    plt.close(fig)


if __name__=="__main__":
    overview()
    transfer()
