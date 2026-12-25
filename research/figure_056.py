"""056. Fixed-gate results and the exact-duplicate mechanism."""

import csv
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np

ROOT = Path("results/056")
INK, GRAY, RED, TEAL, BLUE = "#182f49", "#53657a", "#ac4527", "#007e77", "#555aaa"


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def make():
    m = read("multiplicity_summary.csv")
    g = read("gate.csv")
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
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.8, 6.1), width_ratios=[0.9, 1])
    fig.subplots_adjust(left=0.095, right=0.96, top=0.72, bottom=0.22, wspace=0.55)
    fig.text(0.04, 0.90, "Общий шум, дубликаты и риск ансамбля", weight="bold", size=21)
    fig.text(
        0.04,
        0.837,
        "056    /    Слева два равноценных разбиения одного корня. Справа шесть миров с разными сигналами.",
        size=12,
        color=GRAY,
    )
    a.set_title("Как часто побеждает группа копий", loc="left", weight="bold", size=12.5, pad=14)
    b.set_title("Общий шум минус контроль", loc="left", weight="bold", size=12.5, pad=14)
    for name, color, label in (
        ("independent", RED, "Независимый шум"),
        ("shared", TEAL, "Общий шум"),
    ):
        v = [
            100
            * float(
                next(
                    r
                    for r in m
                    if r["scenario"] == "tie" and r["method"] == name and int(r["copies"]) == t
                )["p_group"]
            )
            for t in (1, 4, 16)
        ]
        a.plot(range(3), v, color=color, marker="o", ms=9, lw=2.5, label=label)
        for i, y in enumerate(v):
            if i or name == "shared":
                a.annotate(
                    f"{y:.1f}%",
                    (i, y),
                    xytext=(0, 12 if name == "independent" else -20),
                    textcoords="offset points",
                    ha="center",
                    color=color,
                )
    a.set_xticks(range(3), ["1", "4", "16"])
    a.set_yticks(range(40, 101, 10), [f"{i}%" for i in range(40, 101, 10)])
    a.set_ylim(38, 106)
    a.set_xlim(-0.15, 2.18)
    a.legend(frameon=False, loc="upper left", fontsize=10)
    a.set_xlabel("Число копий, включая оригинал", labelpad=10)
    b.axvline(0, color=INK, lw=1)
    for i, r in enumerate(g):
        lo, avg, hi = [1000 * float(r[k]) for k in ("lo", "mean", "hi")]
        color = TEAL if avg < 0 else RED
        b.plot([lo, hi], [i, i], color=color, lw=2.5)
        b.scatter(avg, i, color=color, s=72, edgecolor="white", zorder=3)
    b.set_yticks(range(len(g)), [r["right"] for r in g])
    b.set_ylim(len(g) - 0.45, -0.58)
    b.set_xlabel("Разность Log Loss × 1 000", labelpad=10)
    for ax, axis in [(a, "y"), (b, "x")]:
        ax.set_axisbelow(True)
        ax.tick_params(pad=7, length=0)
        ax.spines[:].set_visible(False)
        ax.grid(axis=axis, color="#e1e9ee")
    fig.text(
        0.04,
        0.042,
        "Справа 128 меток, 40 шагов и 64 истории на мир. Интервалы показывают ±1,96 ошибки Монте-Карло. Слева от нуля лучше общий шум.",
        color=GRAY,
        size=10,
    )
    fig.savefig(ROOT / "comparison.png", dpi=154)
    plt.close(fig)


if __name__ == "__main__":
    make()
