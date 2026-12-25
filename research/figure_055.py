"""Plot paired event counts and risk discrepancies for 055."""

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

FOLDER = Path("results/055")
INK, GRAY = "#192f49", "#63768b"
COLORS = ("#007e77", "#d06337", "#5361a1", "#b03e54")
RULES = ("history", "zero", "shuffle")
NAMES = ("История", "Ноль", "Перестановка")


def load(name):
    with (FOLDER / (name + ".csv")).open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def figure():
    a = {r["policy"]: r for r in load("trace_policy")}
    b = {(r["world"], r["method"], r["control"]): r for r in load("matched")}
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": GRAY,
            "xtick.color": GRAY,
            "ytick.color": INK,
        }
    )
    fig, (top, bot) = plt.subplots(2, 1, figsize=(11.5, 8.2), height_ratios=[1, 1.3])
    fig.subplots_adjust(left=0.18, right=0.95, top=0.81, bottom=0.15, hspace=0.79)
    fig.text(0.04, 0.93, "Как штраф меняет обучение дерева", size=21, weight="bold")
    fig.text(
        0.04,
        0.876,
        "055   /   Проверка выбора на одной и той же очереди листьев и повторное обучение пней",
        color=GRAY,
        size=12,
    )
    top.set_title("Доля изменений в LightGBM, %", loc="left", weight="bold", pad=16)
    left = np.zeros(3)
    for k, color, title in zip(
        ("threshold", "feature", "leaf", "stop"), COLORS, ("Порог", "Признак", "Лист", "Остановка")
    ):
        v = np.array([100 * int(a[m][k]) / int(a[m]["states"]) for m in RULES])
        top.barh(np.arange(3), v, left=left, height=0.52, color=color, label=title)
        left += v
    top.set_xlim(0, max(left) * 1.14 + 0.1)
    for i, r in enumerate(left):
        top.annotate(f"{r:.1f}%", (r, i), xytext=(7, 0), textcoords="offset points", va="center")
    top.set_yticks(range(3), labels=NAMES)
    top.invert_yaxis()
    top.legend(
        ncol=4, frameon=False, bbox_to_anchor=(0.0, -0.23), loc="upper left", borderaxespad=0.0
    )
    bot.set_title(
        "Средняя абсолютная разность Log Loss относительно штрафа за историю × 1 000",
        loc="left",
        weight="bold",
        pad=17,
    )
    for j, (key, label, col) in enumerate(
        [
            ("standard", "Обычный рост", INK),
            ("length", "Та же длина", COLORS[1]),
            ("mask", "Та же длина и повторы", COLORS[0]),
        ]
    ):
        vals = [
            1000
            * float(b[w, "history", "length" if not j else key]["mae" if j else "baseline_mae"])
            for w in ("regular", "proxy", "duplicate", "rare")
        ]
        bot.barh(np.arange(4) + (j - 1) * 0.25, vals, height=0.198, color=col, label=label)
    bot.set_yticks(range(4), labels=["Независимые", "Прокси 0,95", "Копии", "4 события"])
    bot.invert_yaxis()
    bot.legend(
        ncol=3, frameon=False, bbox_to_anchor=(0.0, -0.17), loc="upper left", borderaxespad=0.0
    )
    for ax in (top, bot):
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8)
        ax.grid(axis="x", color="#e2e8ef")
        ax.set_axisbelow(True)
    fig.text(
        0.04,
        0.026,
        "Вверху учтены состояния с доступным обычным разбиением начиная с третьего дерева. Внизу — 64 истории на мир и 40 шагов.",
        color=GRAY,
        size=10,
    )
    fig.savefig(FOLDER / "mechanism.png", dpi=154)
    plt.close(fig)


if __name__ == "__main__":
    figure()
