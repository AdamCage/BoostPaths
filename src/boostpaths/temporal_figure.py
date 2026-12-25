"""Reproduce the two-panel temporal simulation chart from the released 037 aggregates."""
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

INK, MUTED, GRID = "#142F48", "#445D72", "#D8E3EB"
ORANGE, BLUE, TEAL, PLUM = "#BB4D22", "#365FAC", "#00766E", "#82438E"
PROFILES = (("free", ORANGE, "o"), ("bounded", BLUE, "s"), ("conservative", TEAL, "D"))
HORIZONS = ("h0", "x05", "x10", "x15")


def _read(folder):
    manifest = json.loads((folder/"manifest.json").read_bytes())

    def checked(filename):
        source = folder/filename
        if sha256(source.read_bytes()).hexdigest() != manifest["files"][filename]:
            raise ValueError(f"{filename} does not match the 037 manifest")
        with source.open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    means = {(r["method"], r["horizon"]): r for r in checked("means.csv")}
    drift = checked("drift.csv")
    psi = []
    for h in HORIZONS:
        rows = [r for r in drift if r["period"] == h]
        if len(rows) != 72 or len({(r["world"], r["rep"]) for r in rows}) != 72:
            raise ValueError("Expected 72 independent histories")
        psi.append(float(np.mean([float(r["psi_mean"]) for r in rows])))
    for name, _, _ in PROFILES:
        for field in ("train", "validation", "test"):
            if len({float(means[name, h][field]) for h in HORIZONS}) != 1:
                raise ValueError(f"{name} has inconsistent pre-shift losses")
    return means, psi


def _number(value, digits=3):
    return f"{value:.{digits}f}".replace(".", ",")


def _axes(fig, x, width, title, caption):
    ax = fig.add_axes((x, .266, width, .425))
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=.9)
    ax.tick_params(length=0, pad=8, labelsize=10.6, labelcolor=MUTED)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: _number(y, 2)))
    fig.text(x, .797, title, color=INK, fontsize=14.1, weight="bold")
    fig.text(x, .753, caption, color=MUTED, fontsize=10.2)
    return ax


def _periods(fig, means):
    ax = _axes(fig, .071, .408, "Средний Log Loss по периодам",
               "В будущем H сдвиг равен 1,5. Пунктир ведёт к H₀ без сдвига.")
    ax.set(xlim=(-.59, 3.92), ylim=(.175, .614), yticks=np.arange(.20, .61, .10),
           xticks=range(4), xticklabels=("Train", "Validation", "Test", "Будущее"))
    ax.axvspan(2.55, 3.92, color="#F1F6F9", lw=0., zorder=0)
    for i, (name, color, marker) in enumerate(PROFILES):
        before = [float(means[name, "h0"][k]) for k in ("train", "validation", "test")]
        high, control = [float(means[name, h]["holdout"]) for h in ("x15", "h0")]
        # Slight horizontal dodge separates the three nearly coincident
        # markers within each period. All heights retain their recorded values.
        offset = (i-1)*.063
        x = np.arange(4)+offset
        ax.plot(x, [*before, high], color=color, lw=2., marker=marker, ms=6.2,
                markeredgecolor="white", markeredgewidth=.75, zorder=3+i, label=name)
        ax.plot(x[2:], [before[-1], control], color=color, lw=1.6, ls=(0, (3, 2)),
                marker=marker, ms=5.8, markevery=[1], markeredgewidth=1.5,
                markerfacecolor="white", zorder=3+i)
        for value, label_y in ((high, .600-.038*i), (control, .382-.038*i)):
            ax.plot([x[-1]+.045, 3.34], [value, label_y], color=color, lw=1., alpha=.85)
            ax.text(3.38, label_y, _number(value), va="center", color=color, weight="bold",
                    fontsize=10.5)
        ax.text(x[0]-.078, before[0], _number(before[0]), color=color, fontsize=10.2,
                weight="bold", va="center", ha="right")
    ax.legend(loc="lower center", bbox_to_anchor=(.49, -.365), frameon=False, ncol=3,
              handlelength=1.8, columnspacing=1.15, handletextpad=.45,
              labelcolor="linecolor", prop=dict(size=10.6, weight="bold"))


def _stability(fig, means, psi):
    ax = _axes(fig, .567, .390, "Разброс потерь у conservative",
               "Амплитуда сдвига признаков в будущем возрастает слева направо.")
    ax.set(xlim=(-.25, 3.31), ylim=(-.015, .255), yticks=np.arange(0., .251, .05),
           xticks=range(4), xticklabels=("0 (H₀)", "0,5", "1,0", "1,5"))
    for key, label, color, marker, offsets in (
        ("spread", "S за 4 периода", TEAL, "D", (.019, -.017, -.017, -.017)),
        ("absolute", "|H − Test|", PLUM, "o", (-.016, .020, .020, .020)),
    ):
        values = [float(means["conservative", h][key]) for h in HORIZONS]
        ax.plot(range(4), values, color=color, lw=2.3, marker=marker, ms=7.6,
                markeredgecolor="white", markeredgewidth=.8, label=label)
        for j, value in enumerate(values):
            ax.text(j, value+offsets[j], _number(value), color=color, ha="center",
                    va="center", fontsize=10.5, weight="bold")
    for j, value in enumerate(psi):
        ax.text(j, -.184, _number(value), ha="center", color=MUTED, fontsize=10.1,
                transform=ax.get_xaxis_transform())
    ax.text(-.31, -.184, "PSI", ha="right", color=MUTED, fontsize=10.1, weight="bold",
            transform=ax.get_xaxis_transform())
    ax.legend(loc="lower center", bbox_to_anchor=(.5, -.365), frameon=False, ncol=2,
              handlelength=1.9, handletextpad=.5, columnspacing=1.6,
              labelcolor="linecolor", prop=dict(size=10.6, weight="bold"))


def plot(output=Path("results/041/simulation.png")):
    means, psi = _read(Path("results/037"))
    fig = plt.figure(figsize=(13.5, 7.6), facecolor="white")
    fig.text(.037, .921, "При сдвиге признаков средний Log Loss растёт у всех трёх профилей",
             fontsize=19, weight="bold", color=INK)
    fig.text(.038, .868, "Опыт 037  •  72 кредитные симуляции  •  LightGBM  •  "
             "В каждом профиле выбран лучший из восьми запусков по валидации.",
             color=MUTED, fontsize=11.2)
    _periods(fig, means)
    _stability(fig, means, psi)
    fig.text(.038, .069, "S — стандартное отклонение четырёх потерь. "
             "|H − Test| — модуль изменения потери. Сначала считаем обе величины в каждой симуляции.",
             color=MUTED, fontsize=10.1)
    fig.text(.038, .028, "PSI усреднён по признакам и симуляциям относительно Train. "
             "При сдвиге меняется состав заёмщиков, условный риск при заданных признаках сохраняется.",
             color=MUTED, fontsize=10.1)
    output = Path(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path("results/041/simulation.png"))
    plot(cli.parse_args().out)
