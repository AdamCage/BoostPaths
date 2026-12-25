"""046. Two historical SBA 504 series, using only archived aggregate measurements."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

from .temporal_figure import INK, MUTED, GRID, ORANGE, TEAL, _number

PROFILES = (("free", ORANGE, "o", "Свободный"),
            ("conservative", TEAL, "D", "Консервативный"))
YEARS = {"A": ("1991–1995", "2002–2005", "2012–2013", "2015"),
         "B": ("1996–06.2000", "2006–2009", "2016–2017", "2019–2020")}
PERIODS = ("train", "validation", "test", "holdout")


def read(folder):
    manifest = json.loads((folder / "manifest.json").read_bytes())

    def checked(filename):
        path = folder / filename
        if manifest["stage"] != 46 or sha256(path.read_bytes()).hexdigest() != manifest["files"][filename]:
            raise ValueError(f"{filename} differs from the 046 manifest")
        return path

    summary = json.loads(checked("summary.json").read_bytes())
    with checked("means.csv").open(encoding="utf-8", newline="") as stream:
        rows = {(r["series"], r["method"]): r for r in csv.DictReader(stream)
                if r["horizon"] == "far" and r["series"] in YEARS}
    with checked("drift.csv").open(encoding="utf-8", newline="") as stream:
        series = {v["rep"]: k for k, v in summary["series"].items()}
        events = {(series[int(r["rep"])], r["period"]): (int(r["events"]), int(r["n"]))
                  for r in csv.DictReader(stream)}
    for s in YEARS:
        for profile, *_ in PROFILES:
            for scale in ("raw", "slope"):
                row = rows[s, profile + "_" + scale]
                for period, label in zip(("train", "validation", "test", "far"), "TVEH", strict=True):
                    count, n = events[s, period]
                    np.testing.assert_allclose(float(row[label + "_rate"]), count / n, atol=1e-14)
                np.testing.assert_allclose(float(row["H_predicted"]) - float(row["H_rate"]),
                                           float(row["H_calibration"]), atol=1e-14)
    if {(r["series"], r["period"], r["minimum"]) for r in summary["below_minimum"]} != {
            ("B", "near", 20), ("B", "far", 20)}:
        raise ValueError("Check the exploratory event threshold")
    return rows, events


def losses(fig, x, series, rows):
    fig.text(x-.024, .758, f"Серия {series}    ·    Log Loss", color=INK, fontsize=14.5, weight="bold")
    ax = fig.add_axes((x, .431, .244, .292))
    ax.set(xlim=(-.48, 3.48), ylim=(0., .51), yticks=np.arange(0., .51, .1),
           xticks=range(4), xticklabels=("Train", "Validation", "Test", "Дальний H"))
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.axvspan(2.52, 3.48, color="#F1F6F9", lw=0., zorder=0)
    ax.grid(axis="y", color=GRID, lw=.9)
    ax.tick_params(length=0, pad=8, labelcolor=MUTED, labelsize=10.4)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: _number(y, 1)))
    for j, year in enumerate(YEARS[series]):
        ax.text(j, -.207, year, color=MUTED, fontsize=9.0, ha="center",
                transform=ax.get_xaxis_transform())
    coord = ax.get_xaxis_transform()
    for k, (scale, caption) in enumerate((("raw", "До калибровки"), ("slope", "После калибровки"))):
        level = -.356 - .34*k
        ax.text(-.66, level, caption, color=INK, weight="bold", fontsize=9.8,
                ha="left", va="center", transform=coord)
        ax.plot([.84, 3.48], [level, level], transform=coord, lw=.9, color=GRID, clip_on=False)
        for i, (profile, color, marker, _) in enumerate(PROFILES):
            row = rows[series, f"{profile}_{scale}"]
            values = [float(row[p]) for p in PERIODS]
            # Small horizontal offsets separate models evaluated on the same cohorts.
            ax.plot(np.arange(4) + (i-.5)*.11, values, color=color, marker=marker,
                    lw=2 if k else 1.4, ls="-" if k else (0, (3, 2)), ms=6.9 if k else 5.7,
                    markerfacecolor=color if k else "white", markeredgecolor="white" if k else color,
                    markeredgewidth=.8 if k else 1.4, zorder=3+k)
            y = level - .108*(i + 1)
            ax.plot([-.59], [y], marker=marker, ms=6.1, markeredgecolor=color,
                    markerfacecolor=color if k else "white", markeredgewidth=1.3,
                    transform=coord, clip_on=False)
            for j, value in enumerate(values):
                ax.text(j, y, _number(value, 4), ha="center", va="center",
                        fontsize=9.8, weight="bold", color=color, transform=coord)


def probability(fig, rows, events):
    x = .666
    fig.text(x, .758, "Дальний H    ·    риск списания", color=INK, fontsize=14.5, weight="bold")
    fig.text(x, .712, "Средний прогноз после калибровки и доля списаний",
             fontsize=10.5, color=MUTED)
    for i, s in enumerate(YEARS):
        top = .65 - .267*i
        m, total = events[s, "cal"]
        fig.text(x, top, f"Серия {s}", fontsize=11.6, color=INK, weight="bold")
        fig.text(.967, top, "Списания в выборке калибровки  " + _number(100*m/total, 3) + "%",
                 fontsize=10, color=MUTED, ha="right")
        ax = fig.add_axes((x, top-.196, .301, .17))
        ax.set(xlim=(0., 1.), ylim=(3, 0))
        ax.set_axis_off()
        count, n = events[s, "far"]
        bars = [(label, color, float(rows[s, profile + "_slope"]["H_predicted"]))
                for profile, color, _, label in PROFILES]
        bars.append(("Доля списаний", INK, count/n))
        for j, (name, color, value) in enumerate(bars):
            ax.text(0., j+.49, name, color=color, va="center", fontsize=10.4)
            ax.barh(j+.49, .48, left=.348, height=.28, color="#EEF3F7")
            ax.barh(j+.49, value/.12*.48, left=.348, height=.28, color=color)
            ax.text(1., j+.49, _number(100*value, 3) + "%", va="center", ha="right",
                    fontsize=10.6, weight="bold", color=color)


def plot(folder=Path("results/046")):
    rows, events = read(folder)
    fig = plt.figure(figsize=(16.7, 9.3), facecolor="white")
    fig.text(.035, .926, "После калибровки обе модели завысили риск списания на дальнем горизонте",
             fontsize=20.2, color=INK, weight="bold")
    fig.text(.036, .872, "Опыт 046   •   Выдачи SBA 504   •   Списание в течение пяти лет с первой выдачи"
             "   •   Две календарные серии из среза на 30 сентября 2026 года", fontsize=11.2, color=MUTED)
    fig.text(.036, .815, "●  Свободный профиль", color=ORANGE, fontsize=11, weight="bold")
    fig.text(.2, .815, "◆  Консервативный профиль", color=TEAL, fontsize=11, weight="bold")
    fig.text(.408, .815, "Пунктир — исходный прогноз. Сплошная линия — после калибровки со свободным членом и наклоном.",
             color=MUTED, fontsize=10.6)
    for x, s in zip((.06, .37), YEARS, strict=True):
        losses(fig, x, s, rows)
    probability(fig, rows, events)
    near, far = events["B", "near"], events["B", "far"]
    fig.text(.036, .085, (f"В серии B зарегистрировано {near[0]} списаний из {near[1]:,} выдач в ближнем H "
             f"и {far[0]} из {far[1]:,} в дальнем H. Минимум — 20 в каждом периоде. "
             "Сравнение разведочное.").replace(",", " "), fontsize=11.3, color=INK, weight="bold")
    fig.text(.036, .038, "Даты относятся к выдачам. Калибровку оценивали на отдельной части Validation. "
             "Пятилетние горизонты серий пересекаются. Исторические версии признаков неизвестны.",
             fontsize=10.5, color=MUTED)
    fig.savefig(folder / "portfolio.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path("results/046"))
    plot(cli.parse_args().out)
