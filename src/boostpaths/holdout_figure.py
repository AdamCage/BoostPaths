"""Reproduce the two paired external Log Loss contrasts for experiment 028."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from .holdout_data import TASKS

INK, GRAY, LINE = "#162F49", "#465F76", "#D7E2EA"
GREEN, RUST, BLUE = "#00766D", "#B54424", "#3A5897"
PANELS = (("lightgbm", "LightGBM"), ("zero", "zero"))


def _read(folder):
    with (folder / "tasks.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(TASKS) or {r["task"] for r in rows} != set(TASKS):
        raise ValueError("Expected one row per UCI task in 028")
    rows.sort(key=lambda r: (float(r["history"]) - float(r["lightgbm"]), r["task"]))
    if any(int(r["n"]) < 1 for r in rows):
        raise ValueError("Missing task sample size")
    stats = json.loads((folder / "summary.json").read_bytes())["contrasts"]
    delta, intervals = [], []
    for key, _ in PANELS:
        losses = np.array([[float(r["history"]), float(r[key])] for r in rows])
        mean, low, high = (float(stats[key][k]) for k in ("mean", "low", "high"))
        diff = losses[:, 0] - losses[:, 1]
        if (not np.isfinite(losses).all() or np.any(losses < 0)
                or not np.isfinite([mean, low, high]).all() or low > high
                or not np.isclose(mean, diff.mean(), atol=1e-9, rtol=0)):
            raise ValueError(f"Check 028 losses and paired mean against {key}")
        delta.append(diff)
        intervals.append([mean, low, high])
    return rows, np.array(delta) * 1000, np.array(intervals) * 1000


def _number(value):
    if value == 0:
        return "0"
    if abs(value) < .0005:
        return "≈ 0"
    digits = 3 if abs(value) < .005 else 2
    return f"{value:+.{digits}f}".replace(".", ",").replace("-", "−")


def _axis(fig, box, extent, count):
    ax = fig.add_axes(box, facecolor="none")
    ax.spines[:].set_visible(False)
    ax.set_ylim(count - .5, -.5)
    ax.set_yticks([])
    # Same symmetric scale in both panels, with a tighter scale for the means.
    step = 10 ** np.floor(np.log10(extent / 2))
    step *= next(k for k in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if 2*k*step >= extent)
    ticks = step*np.arange(-2, 3)
    labels = [f"{v:g}".replace(".", ",").replace("-", "−") for v in ticks]
    ax.set_xlim(-2.1*step, 2.1*step)
    ax.set_xticks(ticks, labels)
    ax.tick_params(length=0, pad=4, labelsize=9.4, colors=GRAY)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=LINE, linewidth=.8)
    ax.axvline(0, lw=1.2, color=GRAY)
    return ax


def plot(folder=Path("results/028")):
    folder = Path(folder)
    rows, differences, intervals = _read(folder)
    fig = plt.figure(figsize=(12, 11.6), facecolor="white")

    def text(x, y, label, size=10.4, color=INK, bold=False, align="left"):
        fig.text(x, y, label, ha=align, va="center", color=color, size=size,
                 weight="bold" if bold else "normal")

    def band(y, height, color):
        fig.add_artist(Rectangle((.025, y), .95, height, transform=fig.transFigure,
                                 color=color, lw=0., zorder=-1))

    text(.035, .958, "Разница в Log Loss на 22 задачах UCI", 19, bold=True)
    text(.965, .958, "BoostPaths   /   028", 11.5, GRAY, True, "right")
    text(.035, .916, "При выборе разбиения history учитывает прошлую поправку, zero подставляет ноль. "
         "Разницы даны в тысячных Log Loss.", 10.9, GRAY)
    text(.035, .878, "←  Выигрывает history", 10.8, GREEN, True)
    text(.32, .878, "Выигрывает соперник  →", 10.8, RUST, True)
    text(.965, .878, "┊  Порог выигрыша  −1  (−0,001 Log Loss)", 10.5, BLUE, True, "right")

    band(.734, .118, "#F0F5F9")
    text(.035, .823, "Средняя разница", 11.4, bold=True)
    text(.035, .792, "95%-й интервал", 10.4, GRAY)
    text(.035, .763, "по задачам", 10.4, GRAY)

    bottom, top = .102, .672
    pitch = (top - bottom) / len(rows)
    text(.035, .694, "Задача", 10.5, bold=True)
    text(.185, .694, "Строк", 10.5, bold=True, align="right")
    for i, row in enumerate(rows):
        if i % 2 == 0:
            band(top - (i+1)*pitch, pitch, "#F5F8FA")
        y = top - (i+.5)*pitch
        text(.035, y, row["task"])
        text(.185, y, f'{int(row["n"]):,}'.replace(",", " "), 10, GRAY, align="right")

    for j, (_, label) in enumerate(PANELS):
        left = .215 + .385*j
        right = left + .36
        mean, low, high = intervals[j]
        text(left, .823, f"history − {label}", 11.1, bold=True)
        text(right, .823, f"{_number(mean)}   [{_number(low)}  …  {_number(high)}]",
             10.6, INK, True, "right")
        ax = _axis(fig, [left, .768, .36, .033], max(1.2, np.abs(intervals).max()), 1)
        ax.axvline(-1, color=BLUE, linestyle="--", lw=1.5)
        ax.hlines(0, low, high, color=INK, linewidth=2.2)
        ax.plot([low, high], [0, 0], "|", ms=10, mew=1.6, color=INK)
        ax.plot(mean, 0, "D", ms=7, markeredgecolor="white", color=INK)
        text(left, .694, f"history − {label}", 10.5, bold=True)
        text(right, .694, "Разница", 10.5, bold=True, align="right")
        ax = _axis(fig, [left, bottom, .267, top-bottom], max(1., np.abs(differences).max()), len(rows))
        for i, value in enumerate(differences[j]):
            color = GREEN if value < 0 else RUST if value > 0 else GRAY
            ax.hlines(i, 0, value, color=color, lw=1.45)
            ax.plot(value, i, "o", ms=5.8, color=color, markeredgecolor="white", mew=.6)
            text(right, top - (i+.5)*pitch, _number(value), 10.4, color, True, "right")

    text(.035, .050, "У каждой задачи одинаковый вес. Ромбы показывают средние, "
         "отрезки вверху — интервалы по 20 000 бутстреп-выборкам.", 10.2, GRAY)
    text(.035, .025, "У средних и отдельных задач разные шкалы. "
         "Внутри каждой строки шкала общая для обеих панелей.", 10.2, GRAY)
    fig.savefig(folder / "holdout.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    plot()
