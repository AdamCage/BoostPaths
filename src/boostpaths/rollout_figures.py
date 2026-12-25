"""Plot counts reconstructed from the observed-outcome transfer experiments."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

from .cli import sha

INK, GRAY, LINE = "#162F49", "#465F76", "#DDE6EE"
GREEN, BLUE, ORANGE = "#00766D", "#3A5897", "#AF4925"


def pct(x):
    return f"{100*x:.1f}%".replace(".", ",")


def numeric_data(ident):
    folder = Path("results") / ident
    index = json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    metrics = folder/"metrics.csv"
    if sha(metrics) != index["files"][metrics.name]:
        raise ValueError(f"{metrics} differs from its manifest")
    with metrics.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    return folder, rows, index["outcome"]


def rate(rows, name, fields, expected):
    group = [r for r in rows if all(r[k] == str(v) for k, v in fields.items())]
    value = np.mean([int(r[name])/int(r["k"]) for r in group])
    if not abs(value-expected) < 1e-12:
        raise ValueError(f"Summary disagrees for {fields}, {name}")
    return value


def new_figure(title, subtitle):
    fig = plt.figure(figsize=(12, 6.25))
    fig.text(.038, .91, title, fontsize=17.6, weight="bold", color=INK)
    fig.text(.039, .837, subtitle, fontsize=11, color=GRAY)
    return fig


def grid(ax, axis):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=LINE, linewidth=.9)
    ax.tick_params(length=0, pad=6, labelsize=10, labelcolor=GRAY)


def budget():
    folder, rows, outcome = numeric_data("019")
    fig = new_figure("Что даёт история предыдущего расширения лимита",
                     "Полнота поиска 40 крупнейших ошибок при проверке 40 из 400 заявок. "
                     "Сценарий повторного роста риска.")
    methods = (("challenger", GREEN, "o"), ("ratio", ORANGE, "D"), ("ordered", BLUE, "s"))
    budgets = [75, 150, 300, 600]
    for j, (scale, title) in enumerate((("original", "Исходная выручка и долг"),
                                        ("double", "Выручка и долг удвоены"))):
        ax = fig.add_axes([.09+.475*j, .275, .33, .415])
        grid(ax, "y")
        ax.set_title(title, fontsize=12, weight="bold", color=INK, loc="left", pad=13)
        ax.set(xlim=(-.05, 3.08), ylim=(0, .7), xticks=range(4), yticks=np.arange(0, .71, .1))
        ax.set_xticklabels(budgets)
        ax.set_xlabel("Исторические исходы для диагностики", color=GRAY, labelpad=8)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{round(x*100)}%"))
        for method, color, marker in methods:
            y = [rate(rows, method, dict(world="repeat", scale=scale, budget=b),
                      outcome["metrics"][f"repeat_{scale}_{b}"]["recall"][method]) for b in budgets]
            ax.plot(range(4), y, marker=marker, lw=2.2, ms=6.7, color=color,
                    mfc="white" if method == "ordered" else color, mew=1.6,
                    linestyle="--" if method == "ratio" else "-")
            offset = {"ratio": .021, "ordered": -.024}.get(method, 0.) if j else 0.
            ax.text(3.16, y[-1]+offset, pct(y[-1]), va="center", color=color, weight="bold", size=11)
    fig.text(.039, .119, "●   Расхождение с логистической моделью", color=GREEN,
             weight="bold", size=10.4)
    fig.text(.445, .119, "◆   Сумма / выручка", color=ORANGE, weight="bold", size=10.4)
    fig.text(.669, .119, "□   Диагностика с траекторией", color=BLUE, weight="bold", size=10.4)
    fig.text(.039, .05, "32 истории, 3 алгоритма. В обоих случаях скоринг обучен на 3 000 прежних "
             "заявках и 9 новых. Справа изменён масштаб тех же компаний.", color=GRAY, size=9.4)
    fig.savefig(folder/"budgets.png", dpi=150)
    plt.close(fig)


def first_nine():
    folder, rows, outcome = numeric_data("020")
    fig = new_figure("Как часто удаётся найти самую большую ошибку из девяти",
                     "Проверка одной заявки до появления исходов по новым суммам. "
                     "В двух сценариях одного генератора прогнозы совпадают.")
    labels = [("challenger", "Разница прогнозов"), ("ratio", "Сумма / выручка"),
              ("step", "Изменение отношения"), ("ordered", "С траекторией"),
              ("context", "Без траектории"), ("amount", "Только сумма")]
    for j, (law, title) in enumerate((("credit", "Исходная формула"), ("threshold", "Пороговая формула"))):
        ax = fig.add_axes([.231+.40*j, .281, .248, .435])
        grid(ax, "x")
        ax.set_title(title, fontsize=12, weight="bold", color=INK, loc="left", pad=12)
        ax.set(xlim=(0., .62), ylim=(5.57, -.52), xticks=[0., .2, .4, .6], yticks=range(6))
        ax.set_yticklabels([s for _, s in labels] if not j else [""]*len(labels))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{round(x*100)}%"))
        ax.axvline(1/9, color=GRAY, lw=1.3, ls="--", zorder=1)
        for i, (method, _) in enumerate(labels):
            x = [rate(rows, method, dict(law=law, world=w), outcome[f"{law}_{w}"]["recall"][method])
                 for w in ("repeat", "fade")]
            ax.plot(x, [i, i], lw=2, color="#B5C5D2", zorder=2)
            for k, color in enumerate((GREEN, BLUE)):
                ax.scatter(x[k], i, color=color, marker="o" if k == 0 else "s", s=55,
                           edgecolor="white", lw=.65, zorder=4)
                ax.text(1.03+k*.215, i, pct(x[k]), color=color, size=9.9, weight="bold",
                        va="center", transform=ax.get_yaxis_transform())
    fig.text(.038, .147, "●   Надбавка к риску растёт", color=GREEN, size=10.7, weight="bold")
    fig.text(.343, .147, "■   Надбавка уменьшается", color=BLUE, size=10.7, weight="bold")
    fig.text(.644, .147, "– –   Случайный выбор 11,1%", color=GRAY, size=10.7, weight="bold")
    fig.text(.038, .066, "96 историй × 3 алгоритма. В каждой паре сценариев совпадают все доступные "
             "данные и прогнозы. Меняется истинная вероятность.", color=GRAY, size=9.7)
    fig.savefig(folder/"first-nine.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    budget()
    first_nine()
