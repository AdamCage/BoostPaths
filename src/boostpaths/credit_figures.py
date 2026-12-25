"""Recreate the paired path and order-replication figures from checked records."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
from scipy.special import expit

from .cli import sha

INK, GRAY = "#162F49", "#465F76"
GREEN, BLUE, RUST, GRID = "#00766D", "#3A5897", "#B54424", "#DFE7EE"


def checked(ident):
    folder = Path("results") / ident
    saved = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if any(sha(folder / f) != h for f, h in saved["files"].items()):
        raise ValueError(f"Check records of {ident}")
    return folder, saved


def num(x, n=2, sign=False):
    return (f"{x:+.{n}f}" if sign else f"{x:.{n}f}").replace(".", ",").replace("-", "−")


def axis_style(ax, grid):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color=GRID)
    ax.tick_params(length=0, pad=6, labelsize=10, labelcolor=GRAY)


def twins():
    root, _ = checked("016")
    with (root / "traces.csv").open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if (r["n_high"], r["world"], r["algorithm"])
                == ("9", "hidden", "catboost")]
    if len(rows) != 100 or any(r["raw_first"] != r["raw_twin"] for r in rows):
        raise ValueError("Check the matched trace")
    x = np.arange(101)
    base, changed = [np.r_[0., [float(r[k]) for r in rows]] for k in ("raw_first", "raw_same")]
    delta = np.diff(changed-base)
    delta[abs(delta) < 1e-12] = 0.
    turns = np.flatnonzero(delta)
    pos = (delta > 0).sum()
    neg = (delta < 0).sum()
    best = np.argmax(abs(delta))
    fig = plt.figure(figsize=(11.8, 6.35))
    fig.text(.04, .914, "Что увидит бустинг при удвоении суммы", fontsize=18,
             weight="bold", color=INK)
    fig.text(.04, .853, "Синтетический пример   /   CatBoost, 100 деревьев   /   9 крупных заявок из 3 000",
             fontsize=11, color=GRAY)
    ax = fig.add_axes([.09, .426, .665, .355])
    axis_style(ax, "y")
    for raw, color, label in ((changed, GREEN, "Меняется только сумма"),
                              (base, BLUE, "Исходная заявка и её\nудвоенная копия")):
        values = expit(raw)*100
        ax.plot(x, values, color=color, lw=2.4)
        ax.scatter(100, values[-1], color=color, s=34, clip_on=False, zorder=5)
        ax.text(103, values[-1]+.5, num(values[-1])+"%", size=14, color=color, weight="bold")
        ax.text(103, values[-1]-.65, label, size=10, color=INK, va="top")
    ax.set(xlim=(0, 100), ylim=(12, 52), xticks=[], yticks=[15, 20, 25, 30, 35, 40, 45, 50])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{int(value)}%"))
    ax.set_title("Вероятность после каждого дерева", loc="left", size=11, weight="bold", color=INK)
    bars = fig.add_axes([.09, .158, .665, .17])
    axis_style(bars, "y")
    bars.axhline(0, color=GRAY, lw=.7)
    bars.bar(turns+1, delta[turns], color=np.where(delta[turns] > 0, GREEN, RUST), width=.77)
    bars.set(xlim=(0, 100), ylim=(-.032, .077), yticks=[-.02, 0, .03, .06])
    bars.yaxis.set_major_formatter(FuncFormatter(lambda value, _: num(value)))
    bars.set_title("Вклад дерева в разницу логитов, если меняется только сумма", loc="left",
                   size=11, weight="bold", color=INK, pad=8)
    bars.set_xlabel("Номер дерева", color=GRAY)
    bars.text(103, .052, f"{pos} дерева усилили рост", size=10, weight="bold", color=GREEN)
    bars.text(103, .028, f"{neg} дерева ослабили рост", size=10, weight="bold", color=RUST)
    bars.text(103, -.005, f"Самый большой вклад\nдало дерево № {best+1}", size=10,
              color=GRAY, va="center")
    fig.text(.04, .026, "Сумма выросла с 25 до 50 млн. Если выручка и долг тоже удвоились, "
             "все 100 промежуточных оценок совпали.", color=GRAY, fontsize=10)
    fig.savefig(root / "paths.png", dpi=155)
    plt.close(fig)


def replication():
    root, data = checked("017")
    results = data["outcome"]
    rows = (("up", "Сумма повышает риск"), ("null", "Только коэффициенты"),
            ("down", "Сумма снижает риск"))
    pairs = (("ordered_permuted", "Порядок деревьев против перестановки", BLUE),
             ("ordered_amount", "Полная диагностика против простой", GREEN))
    fig = plt.figure(figsize=(12.2, 5.85))
    fig.text(.035, .906, "Помогает ли порядок деревьев находить крупные ошибки?", color=INK,
             fontsize=17, weight="bold")
    fig.text(.035, .835, "Новые заявки на 25–50 млн с типичными коэффициентами. "
             "Разница полноты поиска в процентных пунктах.", color=GRAY, fontsize=11)
    for j, (suffix, label, color) in enumerate(pairs):
        ax = fig.add_axes([.218+j*.405, .305, .252, .39])
        axis_style(ax, "x")
        ax.set_xlim(-4., 3.)
        ax.set_xticks(np.arange(-4, 4))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: num(v, 0)))
        ax.set_ylim(2.5, -.5)
        ax.axvline(0, color=INK, lw=1.1)
        ax.set_yticks(range(3), [r[1] for r in rows] if j == 0 else [""]*3)
        ax.set_title(label, loc="left", weight="bold", pad=14, size=10.4, color=INK)
        for i, (world, _) in enumerate(rows):
            record = results[f"typical_{world}_{suffix}"]
            gain, low, high = (100*record[k] for k in ("gain", "low", "high"))
            ax.errorbar(gain, i, xerr=[[gain-low], [high-gain]], fmt="o", ms=8, capsize=5,
                        color=color, lw=2.4)
            ax.text(1.05, i, num(gain, sign=True), transform=ax.get_yaxis_transform(),
                    size=12, color=color, weight="bold", va="center")
    fig.text(.035, .18, "Положительные значения означают преимущество полной диагностики. "
             "Отрезки показывают 95%-е интервалы по 16 повторам.", color=INK, fontsize=10)
    fig.text(.035, .111, "Слева меняется только порядок деревьев для расчёта признаков. "
             "Справа простая диагностика использует входы скоринга,", color=GRAY, fontsize=10)
    fig.text(.035, .066, "прогноз модели, расстояния по коэффициентам и сумму заявки. "
             "В каждом повторе обе диагностики обучались заново.", color=GRAY, fontsize=10)
    fig.savefig(root / "order.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    twins()
    replication()
