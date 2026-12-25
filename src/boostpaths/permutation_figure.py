"""035. Plot the paired one-minus-avg64 contrasts on a shared scale."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np


INK, GRAY, LINE = "#162F49", "#465F76", "#D7E2EA"
BLUE, GREEN = "#3A5897", "#00766D"


def _read(folder):
    summary = json.loads((folder / "summary.json").read_bytes())
    rows = []
    for group, n in (("old", 22), ("new", 20)):
        for mode in ("tuned", "fixed"):
            r = summary[group][mode]
            mean, low, high = (float(r[key]) for key in ("mean", "low", "high"))
            counts = [r[k] for k in ("wins", "ties", "losses")]
            if (r["level"] != .975 or not np.isfinite([mean, low, high]).all() or low > high
                    or any(type(c) is not int or c < 0 for c in counts) or sum(counts) != n):
                raise ValueError(f"Check 035 summary for {group}/{mode}")
            rows.append((mean, low, high))
    return np.array(rows) * 1000


def _number(value):
    if value == 0:
        return "0"
    if abs(value) < .0005:
        return "≈ 0"
    return f"{value:+.3f}".replace(".", ",").replace("-", "−")


def plot(folder=Path("results/035")):
    folder = Path(folder)
    values = _read(folder)
    fig = plt.figure(figsize=(12.7, 5.85), facecolor="white")

    def text(x, y, label, size=11, color=INK, bold=False, align="left"):
        fig.text(x, y, label, va="center", ha=align, color=color, size=size,
                 weight="bold" if bold else "normal")

    text(.035, .918, "Помогает ли случайность при выборе разбиения?", 19, bold=True)
    text(.965, .918, "BoostPaths   /   035", 11.5, GRAY, True, "right")
    text(.035, .831, "В одном алгоритме роста дерева считаем штраф по одной перестановке "
         "прошлых поправок (one) или усредняем по 64 (avg64).", 10.9, GRAY)

    left, width, bottom, height = .318, .373, .313, .369
    pitch = height / 4
    top = bottom + height
    text(.035, .728, "Задачи UCI", 11.1, bold=True)
    text(.169, .728, "Настройки", 11.1, bold=True)
    text(left, .728, "←  Лучше one", 11.1, bold=True)
    text(left + width, .728, "Лучше avg64  →", 11.1, bold=True, align="right")
    text(.777, .728, "Среднее", 11.1, bold=True, align="right")
    text(.965, .728, "97,5%-й интервал", 11.1, bold=True, align="right")
    fig.add_artist(Rectangle((.025, top-2*pitch), .95, 2*pitch,
                             transform=fig.transFigure, lw=0., facecolor="#F1F5F9", zorder=-1))
    text(.035, top-pitch, "Первые 22", 11.5, bold=True)
    text(.035, top-3*pitch, "Следующие 20", 11.5, bold=True)

    ax = fig.add_axes([left, bottom, width, height], facecolor="none")
    ax.spines[:].set_visible(False)
    ax.set_yticks([])
    ax.set_ylim(3.5, -.5)
    # Keep zero visible even if all intervals are to the same side.
    extent = max(.01, np.abs(values).max())
    lo = min(values.min(), -.22*extent)
    hi = max(values.max(), .22*extent)
    ticks = MaxNLocator(nbins=6, steps=[1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]).tick_values(lo, hi)
    pad = .035 * (ticks[-1] - ticks[0])
    ax.set_xticks(ticks)
    ax.set_xlim(ticks[0] - pad, ticks[-1] + pad)
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−")))
    ax.tick_params(length=0, pad=5, labelsize=10.4, colors=GRAY)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=LINE, linewidth=.9)
    ax.axvline(0, color=INK, lw=1.35)

    for i, (mean, low, high) in enumerate(values):
        label, color, marker = (("Подобраны", BLUE, "o") if i % 2 == 0
                                else ("Фиксированы", GREEN, "D"))
        y = top - (i+.5)*pitch
        text(.169, y, label, 11.0, color, True)
        ax.hlines(i, low, high, color=color, lw=2.6)
        ax.plot([low, high], [i, i], "|", ms=11, mew=1.7, color=color)
        ax.plot(mean, i, marker, ms=8.7, mfc=color, mec="white", mew=1.2)
        text(.777, y, _number(mean), 11.8, color, True, "right")
        text(.965, y, f"[{_number(low)}  …  {_number(high)}]", 10.9, INK, False, "right")

    text(.5, .201, "Разность тестового Log Loss в тысячных     (one − avg64) × 1 000",
         11.3, INK, True, "center")
    text(.035, .113, "При подборе усредняем разности для двух профилей, выбранных для shuffle и zero. "
         "Фиксированные настройки взяты из опыта 033.", 10.5, GRAY)
    text(.035, .050, "В каждой группе задачи имеют одинаковый вес. "
         "Отрезки показывают интервалы при перевыборке целых задач.", 10.5, GRAY)
    fig.savefig(folder / "permutation.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    plot()
