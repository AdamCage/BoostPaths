"""Recreate observed.png from the paired development summaries."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).parent
TASKS = ["breast_cancer", "digits", "diabetes"]
LABELS = ["Два класса", "Десять классов", "Регрессия"]
INK, MUTED, GRID = "#12273c", "#41596e", "#d7e1e9"
GREEN, RED = "#047c69", "#bd471c"


def main():
    keys = ["task","repeat","method"]
    runs = pd.read_csv(ROOT/"observed_runs.csv").groupby(keys).mean()
    table = runs.join(pd.read_csv(ROOT/"observed_pairs.csv").set_index(keys), validate="1:1")
    idx = np.random.default_rng(593042).integers(0,16,size=(20_000,16))
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":INK,"font.size":10.5,
                         "xtick.color":MUTED,"ytick.color":INK})
    fig, axes = plt.subplots(1,4,figsize=(13.8,5.4))
    fig.subplots_adjust(left=.135,right=.975,top=.70,bottom=.245,wspace=.26)
    fig.text(.028,.905,"После сглаживания форма пути хуже воспроизводится",weight="bold",fontsize=19)
    fig.text(.028,.831,"Поздняя память (late) против уменьшения шага (shrink), 128 меток. Меньше — лучше во всех четырёх столбцах.",
             color=MUTED,fontsize=11.5)
    panes = [
        ("late_train_h","Ломаность на Train",(-104,5),[-100,-50,0]),
        ("late_w1_h","Различие Train и Test",(-104,5),[-100,-50,0]),
        ("d","Расхождение формы",(-8,235),[0,100,200]),
        ("risk","Рост риска",(-.002,.039),[0,.01,.02,.03]),
    ]
    for j,(ax,(metric,title,limits,ticks)) in enumerate(zip(axes,panes)):
        ax.set_title(title, fontsize=11, loc="center", weight="bold", pad=18)
        ax.set_xlim(limits)
        ax.set_ylim(-.54,2.60)
        ax.set_yticks([2,1,0],LABELS if not j else [""]*3)
        ax.set_xticks(ticks, [str(v).replace(".",",") if j==3 else f"{v}%" for v in ticks])
        ax.tick_params(length=0,pad=7)
        ax.grid(axis="x",color=GRID,linewidth=.7)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.axvline(0,color=MUTED,lw=.9)
        if j == 3:
            ax.axvline(.01,color=RED,lw=1,linestyle="--")
        for row,task in enumerate(TASKS):
            name = metric
            if metric == "risk":
                name = "end_test_norm_mse" if task=="diabetes" else "end_test_risk"
            data = table.loc[task].reset_index().pivot(index="repeat",columns="method",values=name)
            a,b = data.late.to_numpy(),data.shrink.to_numpy()
            if j < 3:
                delta = 100*(a.mean()/b.mean()-1)
                draws = 100*(a[idx].mean(1)/b[idx].mean(1)-1)
                text = f"{delta:+.1f}%"
            else:
                delta = (a-b).mean()
                draws = (a-b)[idx].mean(1)
                text = f"{delta:+.4f}"
            lo,hi = np.quantile(draws,[.025,.975])
            color = RED if j==2 or (j==3 and delta>.01) else (GREEN if j<2 else INK)
            pos = 2-row
            ax.plot([lo,hi],[pos,pos],color=color,lw=3.3,solid_capstyle="round")
            ax.scatter([delta],[pos],s=65,color=color,edgecolor="white",linewidth=1,zorder=3)
            anchor = "left" if delta < limits[0]+.22*(limits[1]-limits[0]) else "center"
            ax.text(delta,pos+.155,text.replace(".",","),ha=anchor,color=color,fontsize=11,weight="bold",
                    bbox=dict(facecolor="white",edgecolor="none",pad=1.))
    fig.text(.028,.098,"Первые три столбца показывают относительное изменение H, W₁(H) и D. Последний — разность Log Loss или нормированной MSE.",
             color=MUTED,fontsize=10)
    fig.text(.028,.047,"Пунктир — допуск +0,01. Отрезки показывают 95%-е интервалы перевыборки 16 пар на каждой из трёх фиксированных таблиц.",
             color=MUTED,fontsize=10)
    fig.savefig(ROOT/"observed.png",dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    main()
