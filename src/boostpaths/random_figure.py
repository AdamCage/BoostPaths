"""Two paired Log Loss contrasts for 033, drawn from the published task table."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from .holdout_figure import BLUE, GRAY, GREEN, INK, RUST, _axis
from .random_sources import TASKS

# The protocol defines different thresholds for the two questions, in native Log Loss.
_PANELS = (
    ("tuned", "tuned_shuffle", "tuned_lightgbm", "shuffle − LightGBM", -.001),
    ("fixed", "fixed_gaussian", "fixed_expected", "gaussian − expected", 0.),
)


def _read(folder):
    with (folder / "tasks.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(TASKS) or {r["task"] for r in rows} != set(TASKS):
        raise ValueError("Expected one row per UCI task in 033")
    if any(int(r["n"]) < 1 for r in rows):
        raise ValueError("Missing task sample size")
    rows.sort(key=lambda r: (float(r["tuned_shuffle"]) - float(r["tuned_lightgbm"]), r["task"]))
    stats = json.loads((folder / "summary.json").read_bytes())["primary"]
    diffs, intervals = [], []
    for key, first, second, _, _ in _PANELS:
        losses = np.array([[float(r[first]), float(r[second])] for r in rows])
        mean, low, high = (float(stats[key][k]) for k in ("mean", "low", "high"))
        diff = losses[:, 0] - losses[:, 1]
        if (not np.isfinite(losses).all() or np.any(losses < 0)
                or not np.isfinite([mean, low, high]).all() or low > high
                or not np.isclose(mean, diff.mean(), atol=1e-9, rtol=0)):
            raise ValueError(f"Check 033 losses and paired mean for {key}")
        diffs.append(diff)
        intervals.append((mean, low, high))
    return rows, np.array(diffs), np.array(intervals)


def _delta(value):
    """Signed thousandths, including differences close to the zero line."""
    if value == 0:
        return "0"
    if abs(value) < 5e-7:
        return "≈ 0"
    return f"{1000 * value:+.3f}".replace(".", ",").replace("-", "−")


def _verdict(low, high, threshold):
    # Compare before rounding. A failure to demonstrate a gain is not evidence of harm.
    if high < threshold:
        return "Критерий выигрыша выполнен", GREEN
    if low > 0:
        return "У первого метода потери выше", RUST
    if threshold < 0:
        if low > threshold:
            return "Весь интервал выше порога −1", GRAY
        return "Заметный выигрыш не установлен", GRAY
    return "Знак эффекта не установлен", GRAY


def plot(folder=Path("results/033")):
    folder = Path(folder)
    rows, diffs, intervals = _read(folder)
    fig = plt.figure(figsize=(13.2, 12.35), facecolor="white")

    def text(x, y, label, size=10.4, color=INK, bold=False, align="left"):
        fig.text(x, y, label, ha=align, va="center", color=color, size=size,
                 weight="bold" if bold else "normal")

    def band(y, height, color):
        fig.add_artist(Rectangle((.025, y), .95, height, transform=fig.transFigure,
                                 color=color, lw=0., zorder=-1))

    text(.035, .96, "Случайная регуляризация на 20 задачах UCI", 19, bold=True)
    text(.965, .96, "BoostPaths   /   033", 11.5, GRAY, True, "right")
    text(.035, .918, "Разность тестовых потерь в тысячных Log Loss", 11.5, GRAY)
    text(.55, .918, "←  Лучше первый метод", 10.8, GREEN, True)
    text(.965, .918, "Лучше второй метод  →", 10.8, RUST, True, "right")

    text(.035, .866, "Что проверяем", 11.4, bold=True)
    text(.035, .836, "Режим обучения", 10.5, GRAY)
    text(.21, .866, "Даёт ли shuffle заметный выигрыш?", 12.1, bold=True)
    text(.21, .836, "Настройки каждого метода подобраны отдельно.", 10.1, GRAY)
    text(.60, .866, "Полезен ли шум при выборе разбиения?", 12.1, bold=True)
    text(.60, .836, "При фиксированных настройках сравниваем штраф и его среднее.", 9.5, GRAY)
    band(.644, .169, "#EFF4F8")
    text(.035, .786, "Средняя разность", 11.0, bold=True)
    text(.035, .756, "97,5%-й интервал", 10.4, GRAY)
    text(.035, .728, "по задачам", 10.4, GRAY)
    text(.035, .692, "Условие выигрыша", 10.4, BLUE, True)
    text(.035, .663, "Вывод", 10.4, bold=True)

    bottom, top = .112, .589
    pitch = (top - bottom) / len(rows)
    text(.035, .611, "Задача", 10.5, bold=True)
    text(.18, .611, "Строк", 10.5, bold=True, align="right")
    for i, row in enumerate(rows):
        if i % 2 == 0:
            band(top - (i+1)*pitch, pitch, "#F5F8FA")
        y = top - (i+.5)*pitch
        text(.035, y, row["task"])
        text(.18, y, f'{int(row["n"]):,}'.replace(",", " "), 10, GRAY, align="right")

    for j, (_, _, _, label, threshold) in enumerate(_PANELS):
        left = .21 + .39*j
        right = left + .36
        mean, low, high = intervals[j]
        text(left, .786, label, 10.8, bold=True)
        text(right, .786, f"{_delta(mean)}   [{_delta(low)} … {_delta(high)}]",
             10.4, INK, True, "right")
        extent = 1000 * max(abs(threshold), abs(low), abs(high), abs(mean), .00001)
        ax = _axis(fig, [left, .742, .36, .024], extent, 1)
        ax.axvline(1000 * threshold, color=BLUE, linestyle="--", lw=1.6)
        ax.hlines(0, 1000*low, 1000*high, color=INK, linewidth=2.2)
        ax.plot([1000*low, 1000*high], [0, 0], "|", ms=10, mew=1.6, color=INK)
        ax.plot(1000*mean, 0, "D", ms=7.5, markeredgecolor="white", color=INK)
        criterion = "Верхняя граница ниже −1 (−0,001 Log Loss)" if j == 0 else "Верхняя граница ниже нуля"
        text(left, .692, criterion, 10.2, BLUE, True)
        verdict, color = _verdict(low, high, threshold)
        text(left, .663, verdict, 10.4, color, True)

        text(left, .611, label, 10.5, bold=True)
        text(right, .611, "Разность", 10.5, bold=True, align="right")
        # Use separate symmetric ranges since the two effects can differ in scale.
        extent = max(.01, 1000 * np.abs(diffs[j]).max())
        ax = _axis(fig, [left, bottom, .263, top-bottom], extent, len(rows))
        for i, value in enumerate(diffs[j]):
            color = GREEN if value < 0 else RUST if value > 0 else GRAY
            ax.hlines(i, 0, 1000*value, color=color, lw=1.6)
            ax.plot(1000*value, i, "o", ms=6, color=color, markeredgecolor="white", mew=.6)
            text(right, top - (i+.5)*pitch, _delta(value), 10.1, color, True, "right")

    text(.035, .057, "Пределы шкал различаются. Одна единица на каждой шкале равна 0,001 Log Loss.", 10.3, GRAY)
    text(.035, .029, "Ромбы показывают средние с равным весом задач. "
         "Интервалы получены по 40 000 перевыборкам целых задач.", 10.3, GRAY)
    fig.savefig(folder / "random.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot()
