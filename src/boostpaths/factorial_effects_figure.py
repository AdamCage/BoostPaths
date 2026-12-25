"""048. Plot the 16 far-horizon gains and the six simultaneous comparisons."""
import argparse
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

from .temporal_figure import INK, MUTED, GRID, ORANGE, TEAL

FACTORS = ("train_n", "tune_n", "cal_n", "diag_n")
NAMES = ("small", "small_minus_large", *FACTORS)
LABELS = ("Все блоки малы", "Малые − большие", "Обучение", "Подбор", "Калибровка", "Диагностика")
LEVELS = ((500, 5000), (150, 1500), (150, 1500), (150, 1500))
SCALE = 1e6


def read(folder):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    for name in ("gains.csv", "summary.json"):
        if manifest["stage"] != 48 or sha256((folder / name).read_bytes()).hexdigest() != manifest["files"][name]:
            raise ValueError(f"{name} differs from the 048 manifest")
    summary = json.loads((folder / "summary.json").read_bytes())
    with (folder / "gains.csv").open(newline="", encoding="utf-8") as stream:
        rows = [r for r in csv.DictReader(stream) if r["horizon"] == "far" and r["source"] == "expected"]
    table = {tuple(int(r[k]) for k in FACTORS): float(r["gain"]) for r in rows}
    if (len(rows) != len(table) or table.keys() != set(product(*LEVELS))
            or summary["histories"] != 288 or summary["designs"] != 16):
        raise ValueError("Incomplete 048 panel")
    tests = summary["primary"]
    if tuple(r["contrast"] for r in tests) != NAMES:
        raise ValueError("Unexpected 048 comparisons")
    estimates = np.array([[r[k] for k in ("lower", "delta", "upper")] for r in tests])
    cells = np.array([table[key] for key in product(*LEVELS)]).reshape(2, 2, 2, 2)
    if not np.isfinite(estimates).all() or not np.isfinite(cells).all():
        raise ValueError("Expected finite gains and intervals")
    effects = [(cells.take(0, axis=j) - cells.take(1, axis=j)).mean() for j in range(4)]
    np.testing.assert_allclose(estimates[:, 1], [cells.flat[0], cells.flat[0] - cells.flat[-1],
                                                 *effects], rtol=0., atol=1e-13)
    return SCALE * cells.reshape(4, 4), SCALE * estimates


def _number(x):
    return f"{x:+,.0f}".replace(",", " ").replace("-", "−") if x else "0"


def _matrix(fig, cells):
    fig.text(.036, .783, "Выигрыш G при 16 сочетаниях размеров", fontsize=14.1, weight="bold", color=INK)
    fig.text(.036, .738, "В заголовках указано число размеченных строк в каждом блоке.",
             color=MUTED, fontsize=10.4)
    ax = fig.add_axes((.036, .233, .431, .463))
    ax.set(xlim=(-1.8, 4.), ylim=(4., -1.32))
    ax.set_axis_off()

    def label(x, y, text, size=10.2, color=MUTED, weight="normal"):
        ax.text(x, y, text, fontsize=size, color=color, weight=weight, ha="center", va="center")

    for i, size in enumerate(("150", "1 500")):
        x = i * 2
        label(x + 1, -1.05, "Калибровка " + size, 10.7, INK, "bold")
        ax.plot([x + .03, x + 1.97], [-.75, -.75], color=GRID, lw=1.1)
        label(-1.39, x + 1, ("500", "5 000")[i], 11.8, INK, "bold")
    label(-1.39, -.36, "Обучение", 10.)
    label(-.49, -.36, "Подбор", 10.)
    peak = max(np.abs(cells).max(), 1.)
    for i, size in enumerate(("150", "1 500") * 2):
        label(i + .5, -.36, "Диагн. " + size, 9.9)
        label(-.49, i + .5, size, 10.8, INK)
        for j, v in enumerate(cells[i]):
            ink = TEAL if v >= 0 else ORANGE
            strength = abs(v) / peak
            shade = np.ones(3) - (.06 + .94 * strength) * (1. - np.array(to_rgb(ink)))
            ax.add_patch(Rectangle((j+.018, i+.018), .964, .964, color=shade, lw=0))
            label(j+.5, i+.5, _number(v), 13., "white" if strength > .72 else INK, "bold")
    ax.plot([-1.8, 0], [2, 2], color=GRID, lw=1.)
    ax.plot([0, 4], [2, 2], color="white", lw=4)
    ax.plot([2, 2], [0, 4], color="white", lw=4)


def _intervals(fig, estimates):
    fig.text(.508, .783, "Шесть заранее заданных сравнений", fontsize=14.1, weight="bold", color=INK)
    fig.text(.508, .738, "Одновременные 95%-е интервалы для G и разностей G.",
             color=MUTED, fontsize=10.4)
    ax = fig.add_axes((.636, .265, .175, .387))
    positions = [0, 1, 2.45, 3.45, 4.45, 5.45]
    minimum = min(0., estimates.min())
    maximum = max(0., estimates.max())
    pad = max(1., (maximum-minimum) * .075)
    ax.set(xlim=(minimum-pad, maximum+pad), ylim=(6., -.55), yticks=[])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: _number(x)))
    ax.tick_params(length=0, pad=5, labelsize=9.4, labelcolor=MUTED)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=.8)
    ax.axvline(0., color=MUTED, lw=1.1)
    for x, name in ((.508, "Сравнение"), (.844, "Оценка"), (.925, "Интервал")):
        fig.text(x, .675, name, fontsize=10., color=MUTED, ha="left" if x < .6 else "center")
    for y, label, (lo, delta, hi) in zip(positions, LABELS, estimates, strict=True):
        color = TEAL if lo > 0 else ORANGE if hi < 0 else MUTED
        ax.plot([lo, hi], [y, y], color=color, lw=2., marker="|", ms=8., mew=1.45)
        ax.plot(delta, y, "o", ms=8., mec="white", mew=1., color=color)
        ordinate = fig.transFigure.inverted().transform(ax.transData.transform((0, y)))[1]
        fig.text(.508, ordinate, label, va="center", fontsize=10.8, color=INK)
        fig.text(.844, ordinate, _number(delta), ha="center", va="center",
                 fontsize=11.2, color=color, weight="bold")
        fig.text(.925, ordinate, f"[{_number(lo)},  {_number(hi)}]", ha="center", va="center",
                 fontsize=10.2, color=INK)
    fig.add_artist(plt.Line2D([.508, .964], [.518, .518], lw=.9, color=GRID, transform=fig.transFigure))


def plot(folder=Path("results/048")):
    cells, estimates = read(folder)
    all_cross = bool(np.all((estimates[:, 0] <= 0.) & (estimates[:, 2] >= 0.)))
    fig = plt.figure(figsize=(16.9, 9.5), facecolor="white")
    title = ("Выигрыш от учёта порядка деревьев на малых выборках не подтвердился"
             if all_cross else "Как объём данных меняет пользу порядка деревьев для прогноза")
    fig.text(.035, .931, title, fontsize=20.5, color=INK, weight="bold")
    fig.text(.036, .877, "Опыт 048   •   288 парных симуляций   •   В будущей когорте долговая нагрузка "
             "увеличена на 1,25. Прогнозируем изменение разности ожидаемых потерь двух моделей.",
             color=MUTED, fontsize=10.8)
    fig.text(.036, .832, "G = RMSE без признаков порядка − RMSE с ними. Все оценки и границы умножены на 1 000 000.",
             fontsize=11., weight="bold", color=INK)
    _matrix(fig, cells)
    _intervals(fig, estimates)
    fig.text(.036, .173, "Положительное G — ошибка ниже", fontsize=10.7, weight="bold", color=TEAL)
    fig.text(.266, .173, "Отрицательное G — ошибка выше", fontsize=10.7, weight="bold", color=ORANGE)
    fig.text(.508, .173, "Все шесть интервалов включают ноль." if all_cross else "Серые интервалы включают ноль.",
             fontsize=10.7, weight="bold", color=INK)
    fig.text(.036, .113, "«Малые − большие» — разность G между двумя крайними сочетаниями. Для каждого "
             "блока из G при малом размере вычитаем G при большом и усредняем по восьми сочетаниям остальных.",
             fontsize=10.5, color=MUTED)
    fig.text(.036, .061, "Размеры меняются внутри одной истории. Интервалы рассчитаны по 20 000 перевыборок "
             "целых историй внутри трёх миров с поправкой на шесть сравнений.",
             fontsize=10.5, color=MUTED)
    fig.savefig(folder / "effects.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path("results/048"))
    plot(cli.parse_args().out)
