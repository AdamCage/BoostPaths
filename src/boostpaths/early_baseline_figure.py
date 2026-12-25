"""043. Reproduce the calibrated stability chart from the archived means."""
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

PROFILES = (("free_slope", ORANGE, "o", "Свободный"),
            ("conservative_slope", TEAL, "D", "Консервативный"))
SCENARIOS = {"h0": "Без сдвига", "near": "Нагрузка +0,625", "far": "Нагрузка +1,25",
             "noise": "Шум", "dependence": "Зависимость", "concept": "Условный риск",
             "joint": "Совместный"}
IDEAL = "#607DA2"


def read(folder):
    info = json.loads((folder / "manifest.json").read_bytes())
    path = folder / "means.csv"
    if info["stage"] != 43 or sha256(path.read_bytes()).hexdigest() != info["files"][path.name]:
        raise ValueError("Check the 043 means against the manifest")
    with path.open(encoding="utf-8", newline="") as stream:
        rows = {(r.pop("method"), r.pop("horizon")): {k: float(v) for k, v in r.items()}
                for r in csv.DictReader(stream)}
    for h in SCENARIOS:
        for profile, *_ in PROFILES:
            row = rows[profile, h]
            np.testing.assert_allclose(row["ideal_shift"] + row["excess_shift"],
                                       row["risk_shift"], atol=1e-12, rtol=0.)
            assert row["ideal_shift"] == rows["free_slope", h]["ideal_shift"]
    return rows


def periods(fig, rows):
    ax = fig.add_axes((.067, .313, .382, .362))
    ax.set(xlim=(-1.5, 3.47), ylim=(.212, .55), yticks=np.arange(.25, .551, .05),
           xticks=range(-1, 4), xticklabels=["Within", "Train", "Validation", "Test", "H far"])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: _number(x, 2)))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=9, labelcolor=MUTED, labelsize=10.4)
    ax.axvspan(-1.5, -.52, color="#F1F6F9", lw=0., zorder=0)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=.8)
    for i, (p, color, marker, label) in enumerate(PROFILES):
        r = rows[p, "far"]
        y = [r[k] for k in ("W_loss", "train", "validation", "test", "holdout")]
        x = np.arange(-1, 4) + (i - .5) * .095
        style = dict(marker=marker, ms=7.6, markeredgecolor="white", markeredgewidth=.9,
                     color=color, lw=2.2)
        ax.plot(x[1:], y[1:], **style)
        ax.plot(x[0], y[0], **style)
        for j, v in enumerate(y):
            above = (i == 0) != (j == 1)
            dx = -10 if j in (1, 3) and above else 0
            if j == 4 and not above:
                dx = 15
            ax.annotate(_number(v), (x[j], v), xytext=(dx, 13 if above else -13),
                        textcoords="offset points", color=color, fontsize=10.1,
                        ha="center", va="center", weight="bold")
        level = .195 - .052*i
        fig.text(.073, level, ("●  " if not i else "◆  ") + label, color=color,
                 fontsize=11, weight="bold")
        for u, field in ((.298, "spread"), (.406, "absolute")):
            fig.text(u, level, _number(r[field], 4), color=color, weight="bold",
                     ha="center", fontsize=11)
    for u, label in ((.298, "Разброс S"), (.406, "|H − Test|")):
        fig.text(u, .242, label, ha="center", color=MUTED, fontsize=10)


def shifts(fig, rows):
    ax = fig.add_axes((.584, .206, .224, .461))
    ax.set(xlim=(-.008, .17), ylim=(6.55, -.55), xticks=[0., .05, .1, .15],
           yticks=range(7), yticklabels=list(SCENARIOS.values()))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: _number(x, 2)))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8, labelcolor=MUTED, labelsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=.8)
    ax.axvline(0, color=MUTED, lw=.9)
    for i, h in enumerate(SCENARIOS):
        baseline = rows["free_slope", h]["ideal_shift"]
        if h == "far":
            ax.axhspan(i-.47, i+.47, xmin=-.49, xmax=1.73, clip_on=False, zorder=-1,
                       color="#EEF5F8", lw=0.)
            ax.get_yticklabels()[i].set_weight("bold")
        for j, (profile, color, *_) in enumerate(PROFILES):
            excess = rows[profile, h]["excess_shift"]
            y = i + (.16 if j else -.16)
            ax.barh(y, baseline, height=.255, color=IDEAL)
            # Opposite signs straddle zero, so neither component hides the other.
            ax.barh(y, excess, left=max(0., baseline), height=.255, color=color)
        for u, value, color in ((1.075, baseline, IDEAL),
                                (1.335, rows["free_slope", h]["excess_shift"], ORANGE),
                                (1.595, rows["conservative_slope", h]["excess_shift"], TEAL)):
            ax.text(u, i, _number(value, 4).replace("-", "−"), transform=ax.get_yaxis_transform(),
                    fontsize=10, color=color, va="center", ha="center", weight="bold" if i==2 else None)
    for u, label, color in ((1.075, "Идеал", IDEAL), (1.335, "Своб.", ORANGE),
                            (1.595, "Конс.", TEAL)):
        ax.text(u, 1.036, label, transform=ax.transAxes, ha="center", weight="bold",
                color=color, fontsize=9.9)
    fig.text(.494, .699, "■  Изменение потери идеального прогноза", color=IDEAL, fontsize=10.1, weight="bold")
    fig.text(.494, .135, "Оранжевый и зелёный отрезки показывают изменение избытка потерь моделей.",
             color=MUTED, fontsize=9.6)


def plot(folder=Path("results/043")):
    rows = read(folder)
    fig = plt.figure(figsize=(15, 8.15), facecolor="white")
    fig.text(.035, .913, "При росте долговой нагрузки растут потери даже идеального прогноза",
             fontsize=19.4, weight="bold", color=INK)
    fig.text(.036, .856, "Опыт 043   •   96 независимых историй в трёх семействах симуляций   •   "
             "LightGBM после калибровки со свободным членом и наклоном", color=MUTED, fontsize=11.2)
    for x, label, subtitle in (
        (.035, "Наблюдаемый Log Loss", "На горизонте far долговая нагрузка увеличена на 1,25."),
        (.494, "Из чего складывается изменение потерь",
         "Ожидаемый Log Loss относительно сценария без сдвига.")):
        fig.text(x, .772, label, color=INK, fontsize=14.3, weight="bold")
        fig.text(x, .731, subtitle, color=MUTED, fontsize=10.6)
    periods(fig, rows)
    shifts(fig, rows)
    fig.text(.035, .065, "Within — новые заёмщики периода Train. Разброс S считаем по Train, Validation, Test и H. "
             "Сначала измеряем S и |H − Test| в каждой истории, затем усредняем.", fontsize=10, color=MUTED)
    fig.text(.035, .026, "Идеальный прогноз знает истинную вероятность события. Избыток потерь — разность "
             "ожидаемых потерь модели и идеального прогноза.", fontsize=10, color=MUTED)
    fig.savefig(folder / "stability.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path("results/043"))
    plot(cli.parse_args().out)
