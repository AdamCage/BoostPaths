"""Rebuild display tables and plots after the numerical protocols are frozen."""
import csv
from collections import defaultdict
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

from .cli import dump, sha
from .cycle3 import read, verify

R = Path("results")
INK = "#172f49"
GREEN = "#00766d"
RED = "#b83c21"
BLUE = "#425f9d"
MUTED = "#496179"
GRID = "#dce5eb"


def rows(ident):
    with (R/ident/"metrics.csv").open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def summarize(records, keys, metrics):
    data = defaultdict(list)
    for row in records:
        data[tuple(str(row[k]) for k in keys)].append(row)
    result = []
    for key, group in data.items():
        values = dict(zip(keys, key))
        for col in metrics:
            xs = [float(r[col]) for r in group if r[col] not in ("", None)]
            values[col] = math.fsum(xs)/len(xs) if xs else None
        result.append(values)
    return result


def display_data():
    fields = ("log_loss", "matched_loss", "ece", "expected_loss", "matched_expected",
              "C", "C_rel", "D", "energy", "train_loss")
    # Average within each table before computing the equal-table average.
    tables = summarize(rows("010"), ("dataset", "noise", "method"), fields)
    clean = [r for r in tables if float(r["noise"]) == 0]
    noisy = [r for r in tables if float(r["noise"]) > 0]
    credit = summarize(rows("011"), ("n_high", "method"), (*fields, "instability", "response_mae",
                       "ordinary_expected", "profile_mae", "reverse_any", "zero_high", "mean_size",
                       "large_sparse", "inside_box", "mean_bias", "prob_mae"))
    calibrated = summarize(rows("012"), ("noise", "method"), ("expected", "calibrated", "log_loss",
                           "adjusted_loss", "ece", "adjusted_ece", "auc", "mean_abs", "slope", "intercept"))
    return dict(by_source=tables, clean=summarize(clean, ["method"], fields),
                noisy=summarize(noisy, ["method"], fields), credit=credit, calibration=calibrated)


def fmt(x, digits=3, sign=False):
    s = f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"
    return s.replace(".", ",").replace("-", "−")


def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, labelsize=10, labelcolor=MUTED)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=.9)
    ax.axvline(0, color=INK, lw=1.05)


def effect_plot(name, outcome):
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    fig.subplots_adjust(left=.16, right=.78, bottom=.22, top=.73)
    style(ax)
    fig.text(.035, .9, "Выигрыш штрафа за длину исчезает после калибровки",
             fontsize=17, weight="bold", color=INK)
    fig.text(.036, .827, "Разница ожидаемого Log Loss между вариантом A и обычным бустингом. "
             "Отрицательные значения в пользу A.", fontsize=10.6, color=MUTED)
    groups = sorted(outcome["comparisons"].items(), key=lambda p: float(p[0]))
    ax.set_yticks(range(len(groups)), [f"{float(k)*100:.0f}%" for k, _ in groups])
    ax.set_ylim(len(groups)-.55, -.45)
    ax.set_xlim(-.053, .007)
    ax.set_xticks(np.arange(-5, 1)*.01)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: fmt(x, 2)))
    ax.set_ylabel("Инверсия меток", labelpad=15, color=MUTED)
    for i, (_, group) in enumerate(groups):
        for j, (field, color, marker) in enumerate((("expected", BLUE, "o"), ("calibrated", GREEN, "D"))):
            p = group[field]
            val = p["mean"]
            y = i+(-.15 if not j else .15)
            ax.errorbar(val, y, xerr=[[val-p["low"]], [p["high"]-val]], fmt=marker, ms=6.5,
                        color=color, capsize=4, lw=1.8)
            ax.text(1.02+j*.145, i, fmt(val, 4, True), transform=ax.get_yaxis_transform(),
                    color=color, fontsize=11, weight="bold" if i == 2 else "normal",
                    ha="left", va="center")
    for x, label, c in ((1.02, "До", BLUE), (1.165, "После", GREEN)):
        ax.text(x, 1.04, label, transform=ax.transAxes, ha="left", color=c, weight="bold", fontsize=10)
    fig.text(.036, .085, "●   До калибровки", color=BLUE, fontsize=11, weight="bold")
    fig.text(.245, .085, "◆   После калибровки", color=GREEN, fontsize=11, weight="bold")
    fig.text(.036, .032, "72 пары на уровень шума   /   95%-е интервалы по повторам внутри трёх "
             "миров   /   300 отдельных чистых меток для калибровки", color=MUTED, fontsize=9.4)
    fig.savefig(name, dpi=145)
    plt.close(fig)


def paired_plot(name, records):
    points = {}
    for r in records:
        if int(r["n_high"]) == 9:
            points[int(r["replicate"]), r["method"]] = r
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.65))
    fig.subplots_adjust(left=.094, right=.96, bottom=.17, top=.715, wspace=.23)
    fig.text(.035, .91, "Сглаживание траектории и точность прогноза",
             color=INK, weight="bold", fontsize=18)
    fig.text(.036, .84, "Адаптивный штраф D против обычного бустинга   /   9 повышенных запросов из 3 000",
             color=MUTED, fontsize=11)
    for k, (ax, field, title) in enumerate(zip(axes, ("C", "expected_loss"),
             ("Изменение кривизны, %", "Изменение ожидаемого Log Loss"), strict=True)):
        style(ax)
        a = np.array([float(points[i, "adaptive"][field]) for i in range(16)])
        b = np.array([float(points[i, "standard"][field]) for i in range(16)])
        delta = (a/b-1)*100 if k == 0 else a-b
        for j, v in enumerate(delta):
            color = GREEN if v < 0 else RED
            ax.plot([0, v], [j, j], lw=2.2, color=color)
            ax.scatter(v, j, color=color, s=24, zorder=4)
        ax.set_title(title, fontsize=12, color=INK, weight="bold", loc="left", pad=12)
        ax.set_yticks(range(16), [str(n+1) if not k else "" for n in range(16)])
        ax.set_ylim(15.75, -.75)
        if k == 0:
            ax.set_xlim(-93, 4)
            ax.set_ylabel("Повтор", color=MUTED, labelpad=9)
            ax.set_xticks([-80, -60, -40, -20, 0])
        else:
            ax.set_xlim(-.0078, .0025)
            ax.set_xticks([-.006, -.004, -.002, 0, .002])
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: fmt(x, 3)))
    fig.text(.036, .049, "В каждом повторе кривизна уменьшилась. Ожидаемые потери снизились в 8 повторах "
             "и выросли в остальных 8.", color=MUTED, fontsize=10.6)
    fig.savefig(name, dpi=145)
    plt.close(fig)


def main():
    for ident in ("010", "011"):
        verify(ident, R/ident)
    manifest = read(R/"012/manifest.json")
    if any(sha(R/"012"/f) != h for f, h in manifest["files"].items()):
        raise ValueError("Check 012 before reporting")
    dump(R/"regularization-tables.json", display_data())
    paired_plot(R/"011/paired.png", rows("011"))
    effect_plot(R/"012/calibration.png", manifest["outcome"])


if __name__ == "__main__":
    main()
