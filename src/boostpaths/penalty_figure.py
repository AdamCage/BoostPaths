"""Plot the main paired decisions from 052 or 053, directly from aggregate tables."""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

INK, GRAY, LINE = "#142f45", "#49647c", "#e0e9ed"
GOOD, BAD, BASE = "#00857d", "#bf5535", "#4965b4"
BACKGROUND = "#fafbfc"


def read(stage, table, **filters):
    with open(f"results/{stage:03}/{table}.csv", encoding="utf-8", newline="") as stream:
        return [r for r in csv.DictReader(stream)
                if all(r[k] == str(v) for k, v in filters.items())]


def number(v, places=2):
    return f"{v:.{places}f}".replace(".", ",").replace("-", "−")


def layout(stage, title, caption, footer):
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.labelcolor": INK, "axes.titlecolor": INK,
                         "text.color": INK, "ytick.color": GRAY, "xtick.color": GRAY,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.bottom": False, "axes.spines.left": False})
    fig = plt.figure(figsize=(13, 6), facecolor=BACKGROUND)
    fig.text(.05, .928, f"BOOSTPATHS    /    {stage:03}      •      LIGHTGBM    /    λ = 0,5    /    80 ДЕРЕВЬЕВ",
             color=GOOD, weight="bold", size=10)
    fig.text(.05, .842, title, fontsize=21, weight="bold")
    fig.text(.05, .786, caption, color=GRAY, size=11.5)
    fig.text(.05, .05, footer, color=GRAY, size=10.4)
    return fig


def grid(ax, title, axis, decimals):
    ax.set_facecolor(BACKGROUND)
    ax.set_title(title, fontsize=13, weight="bold", loc="left", pad=16)
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=LINE)
    ax.tick_params(length=0, pad=8)
    getattr(ax, axis+"axis").set_major_formatter(FuncFormatter(lambda x, _: number(x, decimals)))


def sim():
    fig = layout(52, "На малом Train штраф сильнее снижает разброс потерь",
                 "144 независимые истории со сдвигом признаков. База сравнения — штатный LightGBM, в двух нижних строках — контроли.",
                 "S — стандартное отклонение четырёх Log Loss. Интервалы справа учитывают восемь проверок по Бонферрони.")
    ax = fig.add_axes([.09, .205, .29, .45])
    grid(ax, "Изменение S × 1 000", "y", 1)
    data = read(52, "effects", horizon="shift", mode="fixed")
    y = [float(r["S"])*1000 for r in data]
    ax.bar(range(4), y, color=GOOD, width=.57)
    for i, v in enumerate(y):
        ax.text(i, v-.07, number(v), ha="center", va="top", fontsize=11, weight="bold")
    ax.set_xticks(range(4), ["1 000", "3 000", "5 000", "10 000"])
    ax.set_ylim(-2.05, .03)
    ax.set_xlabel("Наблюдений в Train", labelpad=10)
    ax = fig.add_axes([.615, .205, .33, .45])
    grid(ax, "При 1 000 строках, Δ × 1 000", "x", 0)
    ax.axvline(0, color=GRAY, linewidth=1.2)
    labels = ["Разброс S", "|Holdout − Test|", "Log Loss на Holdout", "S против zero", "S против shuffle"]
    data = read(52, "intervals")
    for j, i in enumerate([0, 1, 2, 5, 6]):
        d, l, u = [1000*float(data[i][k]) for k in ("delta", "lower", "upper")]
        color = GOOD if u < 0 else BASE
        ax.plot([l, u], [j, j], color=color, lw=2.5, solid_capstyle="round")
        ax.scatter(d, j, s=78, color=color, edgecolor=BACKGROUND, zorder=5)
    ax.set_yticks(range(5), labels)
    ax.set_ylim(4.5, -.5)
    ax.set_xlim(-4, 2)
    ax.set_xlabel("Слева от нуля лучше для штрафа", labelpad=10)
    return fig


def real():
    fig = layout(53, "Как менялся эффект штрафа от года к году",
                 "Train из 1 000 строк. В каждом окне усреднены парные разности между штрафом и штатным LightGBM.",
                 "Слева от нуля лучше для штрафа. Календарные окна перекрываются. У Prosper I и II обозначают полугодия.")
    rows = read(53, "paired", mode="fixed", n=1000)
    labels = [str(2009+i) for i in range(14)] + ["2012 I", "2012 II"]
    y = list(range(14))+[15, 16]
    for j, (field, title) in enumerate([("S", "Разброс S"), ("D", "|Holdout − Test|"),
                                          ("holdout_loss", "Log Loss на Holdout")]):
        ax = fig.add_axes([.177+.267*j, .156, .222, .51])
        grid(ax, title + " × 1 000", "x", 1)
        vals = [1000*float(r[field]) for r in rows]
        m = max(abs(v) for v in vals)*1.12
        ax.set_xlim(-m, m)
        ax.locator_params(axis="x", nbins=5)
        ax.axvline(0, color=GRAY, lw=1.1)
        ax.axhline(14, color=LINE)
        for t, v in zip(y, vals, strict=True):
            color = GOOD if v < 0 else BAD
            ax.plot([0, v], [t, t], color=color, lw=2)
            ax.scatter(v, t, s=32, color=color, zorder=4)
        ax.set_yticks(y, labels if j == 0 else [""]*len(y), size=9.6)
        ax.set_ylim(16.7, -.75)
    fig.text(.035, .695, "Holdout", fontsize=11, weight="bold")
    fig.text(.035, .626, "SBA", fontsize=10, weight="bold")
    fig.text(.035, .18, "Prosper", fontsize=10, weight="bold")
    return fig


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=int, choices=(52, 53))
    stage = cli.parse_args().stage
    fig = sim() if stage == 52 else real()
    fig.savefig(Path(f"results/{stage:03}/stability.png"), dpi=135)
