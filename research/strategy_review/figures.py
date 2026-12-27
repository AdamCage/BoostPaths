"""Plot measured contrasts. No training. Run from repository root."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).parent
ink = "#142f43"
good = "#087e76"
bad = "#b45331"
muted = "#52677a"
plt.rcParams.update({"font.family":"DejaVu Sans", "axes.spines.top":False, "axes.spines.right":False,
                     "axes.spines.left":False,"axes.spines.bottom":False, "text.color":ink,
                     "axes.labelcolor":ink, "xtick.color":muted, "ytick.color":ink})


def fmt(x, digits=5):
    return f"{x:+.{digits}f}".replace(".",",").replace("-", "−")


def panel(fig, rect, title, labels, rows, ticks, digits):
    ax = fig.add_axes(rect)
    ax.set_title(title, fontsize=14, fontweight="bold", loc="left", pad=15)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e1e9ee")
    ax.axvline(0, color=ink, lw=1.2)
    for i, row in enumerate(rows):
        c = good if row.delta < 0 else bad
        if row.low <= 0 <= row.high:
            c = muted
        ax.hlines(i,row.low,row.high,lw=2.2,color=c)
        ax.plot(row.delta, i, "o", ms=8, color=c, markeredgecolor="white", markeredgewidth=1)
        ax.text(1.035,i,fmt(row.delta,digits),color=c,fontsize=11,fontweight="bold",
                transform=ax.get_yaxis_transform(), va="center")
    ax.set_yticks(range(len(labels)), labels, fontsize=11)
    ax.set_ylim(len(labels)-.45,-.55)
    ax.set_xticks(ticks)
    ax.set_xlim(ticks[0],ticks[-1])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: fmt(x,3) if x else "0"))
    ax.tick_params(length=0, pad=8)


def pick(table, a, b):
    return table[(table.left==a) & (table.right==b)].iloc[0]


def plot():
    m = pd.read_csv(HERE/"mixture_effects.csv")
    extra = pd.read_csv(HERE/"extra_effects.csv").query("subset == 'all'")
    stress = pd.read_csv(HERE/"stress_effects.csv", keep_default_na=False)
    fig = plt.figure(figsize=(12.8,9.3), facecolor="white")
    fig.text(.055,.949,"Когда индивидуальная длина помогает", fontsize=21, fontweight="bold")
    fig.text(.055,.906,"Разность потерь первого и второго методов. Левее нуля лучше для первого.",
             color=muted,fontsize=12)
    panel(fig,[.375,.557,.48,.256],"CatBoost  •  42 задачи, 128 меток, Log Loss",
          ["Калибровка − полная модель","Общая длина CV − полная модель","Индивидуальная длина − CV",
           "Локальная смесь − общая смесь","Локальная смесь − смесь по амплитуде",
           "Локальная смесь − калибровка"],
          [pick(m,"std_cal","std_full"),pick(m,"std_cv","std_full"),pick(extra,"hard","cv"),
           pick(m,"std_local","std_soft"),pick(m,"std_local","std_amp"),pick(m,"std_local","std_cal")],
          np.arange(-3,4)*.004,5)
    panel(fig,[.375,.178,.48,.218],"Регрессия  •  128 обучений на закон, MSE / Var(Y)",
          ["Длина − CV, исходный контраст","Длина − CV, равные распределения Y",
           "Длина − CV, нулевой сигнал","Группы − CV, равные распределения Y","Группы − CV, нулевой сигнал"],
          [pick(stress[stress.world==w],a,"cv") for a,w in
           [("hard","contrast"),("hard","equal"),("hard","null"),("group_loss","equal"),("group_loss","null")]],
          np.arange(-4,3)*.01,5)
    fig.text(.055,.077,"Отрезки показывают отдельные 95% интервалы. Вверху — перевыборка задач, внизу — разброс по историям.",
             fontsize=10.4,color=muted)
    fig.text(.055,.046,"Серый интервал включает ноль. Масштабы осей различаются. Все данные относятся к разработке.",
             fontsize=10.4,color=muted)
    fig.savefig(HERE/"findings.png",dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    plot()
