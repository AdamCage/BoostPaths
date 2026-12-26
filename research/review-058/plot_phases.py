"""Display measured bias/dispersion and paired terminal risk differences."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from figures import INK, MUTED, GRID, C

HERE = Path(__file__).parent
scores = pd.read_csv(HERE/"phases.csv")
hist = pd.read_csv(HERE/"phase_runs.csv")
assert len(scores) == 264 and len(hist) == 4224
assert np.max(np.abs(scores.entropy+scores.bias+scores.variance-scores.risk)) < 1e-12
labels = {"early":"Память в начале", "even":"Память весь путь", "late":"Память в конце",
          "push_late":"Усилить повороты + память", "late_zero":"Уменьшить шаг",
          "late_mix":"Память + меньший шаг", "push_mix":"Усилить повороты + оба"}
fig, axes = plt.subplots(1,2,figsize=(12.5,5.6),gridspec_kw={"width_ratios":[1.,1.05]})
fig.subplots_adjust(left=.064, right=.97, top=.765, bottom=.22, wspace=.77)
fig.text(.032,.92,"Что происходит после 33-го дерева",fontsize=19,weight="bold")
fig.text(.032,.852,"Три класса, 128 меток, аддитивный сигнал. Среднее по 48 обучающим выборкам при одном наборе тестовых X.",
         fontsize=10.4,color=MUTED)
ax,bx = axes
a = scores.query("n == 128 and world == 'additive' and mode == 'plain'")
ax.axvspan(33,65,color="#f2f6f7")
for i, (v, name) in enumerate([(a.bias, "Ошибка среднего прогноза"),(a.variance,"Цена разброса"),(a.bias+a.variance,"Сумма")]):
    ax.plot(a.step,v,"o-",color=C[i],ms=5,lw=2,label=name)
ax.set(xlim=(0,66),ylim=(0,.34),xticks=a.step,xlabel="Шаг обучения")
ax.set_title("Избыток Log Loss над байесовским риском",loc="left",weight="bold",fontsize=11.2,pad=14)
ax.legend(frameon=False,fontsize=9.4)
ax.grid(axis="y",color=GRID)
bx.set_title("Изменение Log Loss к шагу 65",loc="left",weight="bold",fontsize=11.2,pad=14)
bx.axvline(0,color=INK,lw=1)
bx.axvline(.01,color=C[1],ls="--",lw=1.5)
bx.set(xlim=(-.023,.041),yticks=np.arange(len(labels)),yticklabels=list(labels.values()),
       ylim=(len(labels)-.45,-.55),xlabel="Вариант минус обычный бустинг")
bx.set_xticks([-.02,-.01,0,.01,.02,.03,.04],["−0,02","−0,01","0","0,01","0,02","0,03","0,04"])
bx.grid(axis="y",color=GRID)
for ax in axes:
    ax.tick_params(length=0,pad=6,labelsize=9.4)
    ax.set_axisbelow(True)

for (n, world), g in hist.query("step == 65").groupby(["n","world"]):
    data = g.pivot(index="repeat",columns="mode",values="risk")
    for j,k in enumerate(labels):
        diff = data[k]-data.plain
        if n == 128 and world == "additive":
            bx.errorbar(diff.mean(),j,xerr=1.96*diff.sem(),fmt="o",capsize=3,
                        color=C[0] if diff.mean()<=.01 else C[1],lw=1.7)
    for k in data:
        diff = data[k]-data.plain
        print(n,world,k,round(diff.mean(),6),round(diff.sem(),6))
fig.text(.032,.064,"Слева обычный бустинг. Справа парные разности и ±1,96 стандартной ошибки Монте-Карло. Пунктир показывает допуск +0,01.",
         fontsize=9.2,color=MUTED)
fig.text(.032,.023,"Память означает штраф за смену предыдущей поправки. Последние два режима добавлены после первого расчёта на тех же данных.",
         fontsize=9.2,color=MUTED)
fig.savefig(HERE/"phases.png",dpi=154)
