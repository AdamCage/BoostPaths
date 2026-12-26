"""Manuscript diagnostics from saved aggregates. Run with env/regularization."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
INK, MUTED, GRID = "#182841", "#455e76", "#dce3e9"
C = ["#087d71", "#ce532d", "#4266a1"]
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": GRID})


def style(ax, title):
    ax.set_title(title, fontsize=12, weight="bold", loc="left", pad=12, color=INK)
    ax.grid(axis="y", color=GRID, linewidth=.7)
    ax.axhline(0, color=INK, linewidth=1)
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)


def figure():
    tree = pd.read_csv(HERE / "trees.csv")
    nested = pd.read_csv(HERE / "nested.csv")
    means = tree.groupby("step").mean(numeric_only=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2))
    fig.subplots_adjust(left=.067, right=.982, top=.754, bottom=.22, wspace=.23)
    fig.text(.028, .92, "Где меняется вывод о случайности в бустинге", fontsize=18, weight="bold")
    fig.text(.028, .858, "Разность Log Loss × 1 000. Ниже нуля лучше для первого метода в паре.",
             fontsize=11, color=MUTED)
    ax, bx = axes
    style(ax, "42 задачи, по 128 меток")
    xs = np.arange(4)
    for i, (a, b, label) in enumerate([("Lf", "L", "Новый шум в узле − общий"),
                                       ("Lf", "E", "Новый шум − случайные пороги"),
                                       ("L", "I", "Общий − независимый")]):
        ax.plot(xs, 1000*(means[a]-means[b]), marker="o", markersize=6,
                color=C[i], label=label, linewidth=2)
    ax.set_xticks(xs, means.index.astype(str))
    ax.set_xlabel("Число деревьев")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.set_ylim(-2.6, 3.25)
    style(bx, "22 общие задачи, по 40 деревьев")
    z = nested.query("step == 40").groupby(["task", "n"]).mean(numeric_only=True)
    d = (1000*(z.Lf-z.L)).unstack()
    for line in d.values:
        bx.plot([0, 1], line, color="#a8b7c8", alpha=.78, linewidth=1, marker=".", markersize=6)
    avg = d.mean()
    bx.plot([0, 1], avg, color=C[0], linewidth=3, marker="o", markersize=8)
    for x, val in enumerate(avg):
        bx.annotate(f"{val:+.2f}".replace(".", ","), (x, val), xytext=(12 if x else -12, 0),
                    ha="left" if x else "right", va="center", textcoords="offset points",
                    color=C[0], fontsize=11, fontweight="bold")
    bx.set_xticks([0, 1], ["128 меток", "512 меток"])
    bx.set_xlim(-.35, 1.35)
    bx.set_xlabel("Новый шум в узле − общий шум дерева")
    fig.text(.028, .058, "Слева средние по задачам. Справа серые линии соединяют оценки одной задачи, зелёная линия показывает среднее.",
             fontsize=9.5, color=MUTED)
    fig.text(.028, .021, "Использованы две схемы разбиений на данных разработки. Настройки фиксированы, длина по тесту не выбиралась.",
             fontsize=9.5, color=MUTED)
    fig.savefig(HERE / "mechanism.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    figure()
