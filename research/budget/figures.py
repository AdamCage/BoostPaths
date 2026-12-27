"""Rebuild the study figures from the verified paired tables."""
from analysis import HERE, read
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np


INK="#112d46"
BLUE="#2356a1"
TEAL="#00766c"
RED="#b33b24"
GREY="#496071"
LINE="#d8e2e8"
plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,
                     "axes.spines.right":False,"axes.spines.left":False,
                     "axes.spines.bottom":False,"text.color":INK,"xtick.color":GREY,
                     "ytick.color":INK,"xtick.major.size":0,"ytick.major.size":0,
                     "axes.labelcolor":GREY,"font.size":11})


def decimal(x,digits=3):
    return f"{x:.{digits}f}".replace(".",",").replace("-","−")


def plot():
    e=read(HERE/"effects.csv").query("metric=='logloss' and subset=='all'")
    d=e.query("series=='budget'").set_index("term")
    fig=plt.figure(figsize=(12.7,6.8))
    fig.text(.045,.911,"Сколько даёт адаптация бюджета поиска?",size=21,weight="bold")
    fig.text(.045,.856,"Разность Log Loss после калибровки. Левее нуля лучше первый метод в паре.",color=GREY,size=12)
    ax=fig.add_axes([.225,.222,.33,.506])
    right=fig.add_axes([.663,.222,.305,.506])
    fig.text(.045,.76,"128 меток   /   42 задачи",weight="bold",size=14)
    fig.text(.63,.76,"Вложенные выборки   /   22 задачи",weight="bold",size=14)
    for a in (ax,right):
        a.set_axisbelow(True)
        a.axvline(0,color=INK,lw=1.1,zorder=1)
        a.grid(axis="x",c=LINE,lw=.8)
        a.tick_params(axis="both",pad=6)
        a.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:decimal(x,3) if x else "0"))
        a.tick_params(axis="x",labelsize=10)
    terms=["A-Cat","A-F","A-flat","A-CatCV","AB-A","AC-A","FB-F"]
    labels=["A  −  CatBoost","A  −  F","A  −  flat","A  −  CatBoost CV","AB  −  A","AC  −  A","FB  −  F"]
    for i,term in enumerate(terms):
        row=d.loc[term]
        low,high=(row.low975,row.high975) if i<2 else (row.low,row.high)
        c=BLUE if i<2 else TEAL
        ax.errorbar(row.delta,i,xerr=[[row.delta-low],[high-row.delta]],fmt="o",ms=6.2,
                    capsize=3,c=c,elinewidth=2.2)
    ax.axhline(1.5,color=LINE,lw=1)
    ax.set_yticks(range(len(labels)),labels)
    ax.set_ylim(len(labels)-.45,-.55)
    ax.set_xlim(-.0115,.0067)
    ax.set_xticks([-.01,-.005,0,.005])
    u=e.query("series=='sizes' and term=='A-Cat'").sort_values("B")
    for j,row in enumerate(u.itertuples()):
        right.errorbar(row.delta,j,xerr=[[row.delta-row.low],[row.high-row.delta]],
                       fmt="o",ms=6.2,capsize=3,c=BLUE,elinewidth=2.2)
        right.text(row.delta,j-.26,decimal(row.delta,4),ha="center",color=BLUE,fontsize=10,
                   bbox=dict(facecolor="white",edgecolor="none",pad=1.5))
    right.set_yticks(range(4),[str(k) for k in u.B])
    right.set_ylim(3.47,-.68)
    right.set_xlim(-.011,.0175)
    right.set_xticks([-.01,0,.01])
    fig.text(.045,.105,"Слева первые две строки показывают интервалы 97,5% с поправкой на два сравнения. Остальные интервалы 95%.",size=10.4,color=GREY)
    fig.text(.045,.061,"Справа A сравнивается с CatBoost. В каждой задаче предварительно усреднены четыре повтора.",size=10.4,color=GREY)
    fig.savefig(HERE/"comparisons.png",dpi=155)
    plt.close(fig)


def mechanism():
    data=read(HERE/"costs.csv").query("series=='sizes' and model=='A'").sort_values("B")
    root=read(HERE/"root_curve.csv")
    f=read(HERE/"root_rows.csv")
    fig=plt.figure(figsize=(12.7,6.75))
    fig.text(.045,.914,"Где алгоритм тратит пробы",size=21,weight="bold")
    fig.text(.045,.856,"На 64 метках в 99,3% обращений к поиску алгоритм запрашивает минимальные две пробы.",size=12,color=GREY)
    left=fig.add_axes([.085,.225,.365,.467])
    right=fig.add_axes([.585,.225,.366,.467])
    fig.text(.045,.756,"Бюджет на разных этапах обучения",size=14,weight="bold")
    fig.text(.535,.756,"Потеря сигнала при первом разбиении",size=14,weight="bold")
    for ax in (left,right):
        ax.set_axisbelow(True)
        ax.grid(axis="y",c=LINE,lw=.8)
        ax.tick_params(pad=6)
    for col,name,color in [("early","Деревья 1–128",BLUE),("late","Деревья 385–512",TEAL)]:
        left.plot(range(4),data[col],marker="o",lw=2.3,c=color,label=name)
        for i,v in enumerate(data[col]):
            left.text(i,v+(.62 if col=="early" else -.95),decimal(v,1),ha="center",color=color)
    left.set_xticks(range(4),data.B.astype(str))
    left.set_xlim(-.2,3.2)
    left.set_ylim(0,12.6)
    left.set_ylabel("Среднее число проб на уровень")
    left.set_xlabel("Число меток на обучении",labelpad=9)
    left.legend(frameon=False,loc="upper left",fontsize=10)
    for p,c in ((12,BLUE),(128,TEAL)):
        df=root[(root.p==p)&(root.task!="null")].groupby("k").exact.mean()
        mean=f[(f.p==p)&(f.task!="null")].regret.mean()
        right.plot(df.index,df.values,c=c,lw=2.3,label=str(p)+" признаков")
        right.axhline(mean,c=c,linestyle=(0,(4,3)),lw=1.5)
    right.legend(frameon=False,loc="upper right",fontsize=10)
    right.set_xlim(2,16)
    right.set_xticks(range(2,17,2))
    right.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:decimal(x,2)))
    right.set_xlabel("Фиксированное число проб",labelpad=9)
    right.set_ylabel("Средняя потеря в норме сигнала")
    fig.text(.045,.08,"Слева 22 задачи, первые и последние 128 деревьев. Справа 448 симуляций с сигналом, пунктиром показан результат A.",size=10.3,color=GREY)
    fig.text(.045,.039,"Потеря в норме сигнала измеряется только при первом разбиении. Итоговое качество классификации оценивается отдельно.",size=10.3,color=GREY)
    fig.savefig(HERE/"mechanism.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    plot()
    mechanism()
