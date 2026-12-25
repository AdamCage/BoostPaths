"""047. Compare the four budgets of labeled history using archived aggregates only."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

from .temporal_figure import INK, MUTED, GRID, ORANGE, TEAL, PLUM, BLUE, _number

SIZES = (1000, 3000, 5000, 10000)
PROFILES = {"free": ("Свободный", ORANGE, "o"), "conservative": ("Консервативный", TEAL, "D")}
METHODS = {"order": ("С порядком", PLUM, "o"), "base": ("Без порядка", INK, "s"),
           "plugin": ("По вероятности", BLUE, "^"), "zero": ("Ноль", "#627A8F", "o")}


def read(folder):
    manifest = json.loads((folder / "manifest.json").read_bytes())

    def selected(name, column, keys, **filters):
        path = folder / name
        if manifest["stage"] != 47 or sha256(path.read_bytes()).hexdigest() != manifest["files"][name]:
            raise ValueError(f"{name} differs from the 047 manifest")
        query = dict(mode="budget", horizon="far", **filters)
        with path.open(encoding="utf-8", newline="") as stream:
            rows = [r for r in csv.DictReader(stream)
                    if r[column] in keys and all(r[k] == v for k, v in query.items())]
        data = {(r[column], int(r["n"])): r for r in rows}
        if len(data) != len(rows) or data.keys() != {(k, n) for k in keys for n in SIZES}:
            raise ValueError(f"Incomplete or duplicated budget series in {name}")
        return data

    def values(table, keys, field):
        data = {k: np.array([float(table[k, n][field]) for n in SIZES]) for k in keys}
        if not np.isfinite(list(data.values())).all():
            raise ValueError(f"Nonfinite {field}")
        return data

    means = selected("means.csv", "profile", PROFILES)
    errors = selected("errors.csv", "method", METHODS, source="expected", world="all")
    if (any(float(r["train_rows"]) != n / 2 or float(r["audit_rows"]) != 2400
            or int(r["auc_gap_available"]) != 96 for (_, n), r in means.items())
            or any(int(r["histories"]) != 96 for r in errors.values())):
        raise ValueError("Check labeled, fixed-cohort and available history counts")
    return (values(means, PROFILES, "spread_fixed"), values(means, PROFILES, "auc_gap"),
            values(errors, METHODS, "rmse"))


def _format(value, digits):
    return _number(value, digits).replace("-", "−")


def _panel(fig, left, title, caption, series, styles, digits, delta, label):
    fig.text(left-.021, .786, title, color=INK, fontsize=14.1, weight="bold")
    fig.text(left-.021, .746, caption, color=MUTED, fontsize=10.4)
    ax = fig.add_axes((left, .418, .243, .289))
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=.85)
    ax.tick_params(length=0, pad=8, labelcolor=MUTED, labelsize=10.1)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: _format(y, 3)))
    ax.set(xlim=(-.48, 3.48), xticks=range(4),
           xticklabels=[f"{n:,}".replace(",", " ") for n in SIZES])
    low, high = np.min(list(series.values())), np.max(list(series.values()))
    padding = max(.001, (high - low) * .12)
    ax.set_ylim(low - padding, high + padding)
    if low < 0 < high:
        ax.axhline(0, color=MUTED, lw=.9)
    coord = ax.get_xaxis_transform()
    for i, (name, values) in enumerate(series.items()):
        _, color, marker = styles[name]
        # Open markers keep nearly coincident forecasts visible at the same x.
        hollow = name in ("base", "zero")
        style = dict(marker=marker, ms=10 if hollow else 6.7,
                     markerfacecolor="none" if hollow else color,
                     markeredgecolor=color if hollow else "white",
                     markeredgewidth=1.35 if hollow else .75)
        ax.plot(range(4), values, color=color, lw=1.7 if hollow else 2.1,
                ls=(0, (3, 2)) if hollow else "-", zorder=5 if name == "order" else 3, **style)
        y = -.275 - i * .135
        ax.plot([-.525], [y], transform=coord, clip_on=False, **style)
        for j, v in enumerate(values):
            ax.text(j, y, _format(v, digits), transform=coord, ha="center",
                    va="center", color=color, fontsize=9.9, weight="bold")
    bottom = -.275 - len(series)*.135
    ax.plot([-.63, 3.46], [bottom+.043]*2, transform=coord, clip_on=False, color=GRID, lw=.85)
    ax.text(-.625, bottom-.048, label, fontsize=10.2, weight="bold", color=INK,
            transform=coord, va="center")
    for j, v in enumerate(delta):
        text = ("+" if v > 0 else "") + _format(v, digits)
        ax.text(j, bottom-.048, text, fontsize=9.8, weight="bold", color=INK,
                transform=coord, va="center", ha="center")


def plot(folder=Path("results/047")):
    spread, auc, error = read(folder)
    fig = plt.figure(figsize=(16.9, 9.5), facecolor="white")
    fig.text(.035, .933, "Как объём размеченной истории связан с устойчивостью скоринга",
             fontsize=20.5, color=INK, weight="bold")
    fig.text(.036, .879, "Опыт 047   •   96 парных симуляций   •   По горизонтали — доступное число "
             "строк с исходами. Половина идёт в Train. Долговая нагрузка на дальнем горизонте H увеличена на 1,25.",
             color=MUTED, fontsize=10.8)
    _panel(fig, .065, "Разброс потерь S*", "Четыре оценки Log Loss с общей проверкой",
           spread, PROFILES, 4, spread["free"] - spread["conservative"], "Δ")
    _panel(fig, .388, "Разрыв ROC-AUC", "AUC на Train минус AUC на дальнем H",
           auc, PROFILES, 4, auc["free"] - auc["conservative"], "Δ")
    _panel(fig, .716, "Ошибка прогноза R", "RMSE по ожидаемым потерям",
           error, METHODS, 6, error["base"] - error["order"], "G")

    styles = {**PROFILES, **METHODS}
    for x, (name, (label, color, marker)) in zip((.038, .151, .65, .732, .817, .922),
                                                  styles.items(), strict=True):
        fig.add_artist(plt.Line2D([x], [.832], marker=marker, ms=7.1, color=color,
                                  mfc="white" if name in ("base", "zero") else color, mew=1.3,
                                  transform=fig.transFigure))
        fig.text(x+.009, .832, label, color=color, va="center", fontsize=10.2, weight="bold")
    fig.text(.036, .19, "Δ — свободный профиль минус консервативный для каждого размера.",
             fontsize=10.7, color=INK, weight="bold")
    fig.text(.036, .148, "S* — стандартное отклонение потерь на Train, общей проверочной когорте из 2 400 строк, "
             "Test и H. Значения усреднены по историям.", color=MUTED, fontsize=10.6)
    fig.text(.036, .102, "R — изменение разности ожидаемых потерь свободного и консервативного профилей "
             "от Test до H. Прогноз строится до получения новых исходов.", color=MUTED, fontsize=10.6)
    fig.text(.036, .056, "G — RMSE без признаков порядка минус RMSE с ними. Положительное G означает "
             "меньшую ошибку при учёте порядка. «Ноль» предсказывает отсутствие изменения.",
             color=MUTED, fontsize=10.6)
    fig.savefig(folder / "size.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path("results/047"))
    plot(cli.parse_args().out)
