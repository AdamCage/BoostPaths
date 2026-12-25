"""Plot 057 primary risk differences and the empirical adjustment by mechanism."""

import csv
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = Path("results/057")
INK, TEAL, RED, GRAY = "#192f49", "#007e77", "#ac4527", "#53657a"


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def make():
    gate = read("gate.csv")
    pairs = read("pairs.csv")
    worlds = ["null", "linear", "interaction", "additive", "rare", "proxy"]
    contrasts = {
        r["world"]: r
        for r in pairs
        if r["step"] == "40"
        and r["n"] == "128"
        and r["metric"] == "loss"
        and r["right"] == "shared"
    }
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
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.7, 6.35))
    fig.subplots_adjust(left=0.18, right=0.96, top=0.75, bottom=0.22, wspace=0.61)
    fig.text(0.038, 0.914, "Что даёт адаптация по балансу классов", weight="bold", size=21)
    fig.text(
        0.038,
        0.85,
        "057    /    128 меток, 40 шагов и шесть новых серий по 64 истории",
        color=GRAY,
        size=12,
    )
    a.set_title("Против исходного общего шума", loc="left", weight="bold", size=12.5, pad=14)
    b.set_title("Против семи контролей", loc="left", weight="bold", size=12.5, pad=14)
    for ax, rows, labels in [
        (
            a,
            [contrasts[w] for w in worlds],
            ["Без сигнала", "Линейный", "Взаимодействие", "Аддитивный", "Редкое событие", "Прокси"],
        ),
        (b, gate[:7], [r["right"] for r in gate[:7]]),
    ]:
        ax.axvline(0, color=INK, lw=1)
        for i, r in enumerate(rows):
            lo, mid, hi = [1000 * float(r[k]) for k in ("lo", "mean", "hi")]
            c = TEAL if mid < 0 else RED
            ax.plot([lo, hi], [i, i], color=c, lw=2.2)
            ax.scatter(mid, i, s=70, edgecolor="white", color=c, zorder=3)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(len(labels) - 0.45, -0.58)
        ax.set_axisbelow(True)
        ax.tick_params(pad=7, length=0)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#e1e9ee")
        ax.set_xlabel("Разность Log Loss × 1 000", labelpad=10)
    fig.text(
        0.038,
        0.045,
        "Слева от нуля лучше адаптивное правило. Интервалы показывают ±1,96 ошибки Монте-Карло для заданной смеси генераторов.",
        color=GRAY,
        size=10,
    )
    fig.savefig(ROOT / "comparison.png", dpi=154)
    plt.close(fig)


if __name__ == "__main__":
    make()
