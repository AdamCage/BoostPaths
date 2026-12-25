"""Regenerate the two-panel figure from the published tables, no training."""

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

ROOT = Path("results/054")
NAVY, TEAL, RED, MUTED = "#182f49", "#027766", "#ac4425", "#52647b"


def read(name):
    with (ROOT / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def figure():
    contrasts = [r for r in read("effects") if r["cap"] == "640" and r["metric"] == "logloss"]
    precision = read("precision")
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": NAVY,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": NAVY,
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.2, 5.9), sharey=True, width_ratios=[1.15, 1])
    fig.subplots_adjust(left=0.22, right=0.97, top=0.75, bottom=0.22, wspace=0.16)
    fig.text(0.037, 0.92, "Что меняется при бюджете 128 меток", weight="bold", size=20)
    fig.text(
        0.037,
        0.855,
        "054    /    42 задачи разработки    •    8 разбиений на задачу    •    до 640 деревьев",
        color=MUTED,
        size=12,
    )
    a.set_title("Разность Log Loss × 1 000", loc="left", weight="bold", size=13, pad=14)
    b.set_title("Ошибка Монте-Карло × 1 000", loc="left", weight="bold", size=13, pad=14)
    a.axvline(0, color=NAVY, linewidth=1, zorder=1)
    for i, r in enumerate(contrasts):
        lo, mid, hi = [float(r[k]) * 1e3 for k in ("lo", "mean", "hi")]
        color = TEAL if mid < 0 else RED
        a.plot([lo, hi], [i, i], lw=2.2, color=color)
        a.scatter(mid, i, s=68, edgecolor="white", color=color, zorder=4)
        d = {
            (int(v["repeats"]), int(v["draws"])): 1e3 * float(v["mc_se"])
            for v in precision
            if v["left"] == r["left"] and v["right"] == r["right"]
        }
        xs = [d[k] for k in [(8, 1), (8, 5), (40, 1)]]
        b.plot([min(xs), max(xs)], [i, i], lw=1, color="#a4b7c8")
        for j, (color, style, label) in enumerate(
            [(NAVY, "o", "8 × 1"), (RED, "^", "8 × 5"), (TEAL, "s", "40 × 1")]
        ):
            b.scatter(
                xs[j],
                i + (j - 1) * 0.16,
                s=47,
                marker=style,
                color=color,
                label=None if i else label,
                zorder=4,
            )
    for ax in (a, b):
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.grid(axis="x", color="#e3eaf0")
        ax.tick_params(length=0, pad=8)
        ax.spines[:].set_visible(False)
        for k in range(0, len(contrasts), 2):
            ax.axhspan(k - 0.45, k + 0.45, color="#f2f6f9", zorder=-1)
    a.set_yticks(
        np.arange(len(contrasts)), labels=[r["left"] + "  −  " + r["right"] for r in contrasts]
    )
    a.set_ylim(len(contrasts) - 0.45, -0.58)
    b.set_xlim(left=0)
    b.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.09),
        frameon=False,
        ncol=3,
        handletextpad=0.1,
        columnspacing=1.6,
    )
    a.set_xlabel("Левый лучше   ←   0   →   Правый лучше", labelpad=10)
    fig.text(
        0.037,
        0.041,
        "Слева — среднее и 95% интервал перевыборки задач. Справа — прогноз для 12 задач при разном числе разбиений × семян.",
        color=MUTED,
        size=10,
    )
    fig.savefig(ROOT / "comparison.png", dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    figure()
