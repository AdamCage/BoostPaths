"""050. Compare far-horizon forecasts and verify the far/joint feature-only limitation."""
import argparse
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

from .temporal_figure import INK, MUTED, GRID, ORANGE, TEAL, PLUM, BLUE, _number

METHODS = {"path": ("С порядком", PLUM), "compact": ("Компактный", BLUE),
           "ensemble": ("Ансамбль", TEAL), "zero": ("Ноль", "#687F93")}


def read(folder):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    for name in ("summary.json", "errors.csv", "forecasts.csv.gz", "targets.csv.gz"):
        if manifest["stage"] != 50 or sha256((folder / name).read_bytes()).hexdigest() != manifest["files"][name]:
            raise ValueError(f"{name} differs from the 050 manifest")
    summary = json.loads((folder / "summary.json").read_bytes())

    def paired(name):
        with gzip.open(folder / name, "rt", encoding="utf-8", newline="") as stream:
            rows = [r for r in csv.DictReader(stream) if r["horizon"] in ("far", "joint")]
        data = {(r["world"], int(r["rep"]), r["horizon"]): r for r in rows}
        if len(data) != len(rows) or len(rows) != 2 * summary["histories"]:
            raise ValueError("Incomplete or duplicated far/joint data")
        return data

    forecasts, targets = paired("forecasts.csv.gz"), paired("targets.csv.gz")
    history = [(w, i) for w in ("consumer", "business", "proxy") for i in range(64)]
    for key in history:
        if dict(forecasts[*key, "far"], horizon="joint") != forecasts[*key, "joint"]:
            raise ValueError("Forecasts differ despite identical X")
        for horizon in ("far", "joint"):
            f, t = forecasts[*key, horizon], targets[*key, horizon]
            if any(f[k] != t[k] for k in ("free", "conservative", "test_x", "target_x")):
                raise ValueError("Mismatched models or input hashes")
            if float(t["expected_free"]) - float(t["expected_conservative"]) != float(t["expected"]):
                raise ValueError("Expected relative change differs from the signed loss changes")
    far, joint = (np.array([float(targets[*k, h]["expected"]) for k in history])
                  for h in ("far", "joint"))
    changed = np.count_nonzero(np.sign(far) != np.sign(joint))
    if len(history) != summary["histories"] or changed != summary["twins"]["far_joint"]["expected"]["sign_changes"]:
        raise ValueError("Unexpected count of sign changes")

    with (folder / "errors.csv").open(newline="", encoding="utf-8") as stream:
        rows = [r for r in csv.DictReader(stream) if r["world"] == "all" and r["source"] == "expected"
                and r["horizon"] == "far" and r["method"] in METHODS]
    errors = {(r["target"], r["method"]): float(r["rmse"]) for r in rows}
    if len(errors) != len(rows) or len(errors) != 8 or any(int(r["histories"]) != len(history) for r in rows):
        raise ValueError("Incomplete RMSE table")
    for (target, method), value in errors.items():
        field = {"R": "expected", "M": "expected_free"}[target]
        y = np.array([float(targets[*k, "far"][field]) for k in history])
        z = np.array([float(forecasts[*k, "far"][target + "_" + method]) for k in history])
        np.testing.assert_allclose(value, np.sqrt(np.mean((z - y)**2)), rtol=0., atol=1e-14)
    return errors, changed, summary["specific"]


def _rule(fig, x0, x1, y):
    fig.add_artist(plt.Line2D([x0, x1], [y, y], transform=fig.transFigure, color=GRID, lw=1.))


def _panel(fig, left, title, caption, target, errors):
    fig.text(left, .786, title, color=INK, fontsize=14.9, weight="bold")
    fig.text(left, .741, caption, color=MUTED, fontsize=10.9)
    for offset, label in ((0, "Прогноз"), (.34, "RMSE"), (.412, "Снижение")):
        fig.text(left+offset, .68, label, fontsize=10.8, weight="bold", color=MUTED,
                 ha="center" if offset else "left")
    _rule(fig, left, left+.441, .663)
    bottom, height = .357, .299
    axis = fig.add_axes((left+.099, bottom, .2, height))
    axis.spines[:].set_visible(False)
    axis.set_axisbelow(True)
    axis.set(xlim=(0., max(errors[target, m] for m in METHODS)*1.055), ylim=(3.5, -.5), yticks=[])
    axis.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 3, 5, 10]))
    axis.xaxis.set_major_formatter(FuncFormatter(
        lambda x, _: _number(x, 3 if target == "R" else 2) if x else "0"))
    axis.tick_params(length=0., labelcolor=MUTED, labelsize=10., pad=6)
    axis.grid(axis="x", color=GRID, lw=.9)
    for i, (method, (name, color)) in enumerate(METHODS.items()):
        rmse = errors[target, method]
        axis.barh(i, rmse, height=.5, color=color)
        y = bottom + height*(3.5-i)/4
        fig.text(left, y, name, fontsize=11.6, va="center", color=color, weight="bold")
        fig.text(left+.34, y, _number(rmse, 6), color=INK, fontsize=11.5,
                 weight="bold", va="center", ha="center")
        reduction = 100. * (1. - rmse/errors[target, "zero"])
        change = "—" if method == "zero" else _number(reduction, 1) + "%"
        fig.text(left+.412, y, change, color=MUTED, fontsize=11.4, va="center", ha="center")


def plot(folder=Path("results/050")):
    errors, changes, specific = read(folder)
    fig = plt.figure(figsize=(16.9, 9.5), facecolor="white")
    title = ("Польза порядка деревьев для прогноза изменения разрыва не подтвердилась"
             if not specific else "Как порядок деревьев влияет на прогноз изменения потерь")
    fig.text(.035, .934, title, color=INK, fontsize=20.1, weight="bold")
    fig.text(.036, .878, "Опыт 050   •   192 новые истории   •   В сценарии far долговая нагрузка "
             "увеличена на 1,25. Оцениваем прогноз изменения ожидаемых потерь Log Loss от Test до H.",
             color=MUTED, fontsize=11.1)
    _panel(fig, .036, "R   •   Изменение разрыва между моделями",
           "Из изменения потерь свободной модели вычитаем изменение у консервативной.",
           "R", errors)
    _panel(fig, .523, "ΔM   •   Изменение потерь свободной модели",
           "Из потерь на H вычитаем потери на Test. Положительное ΔM означает ухудшение.",
           "M", errors)
    fig.text(.036, .276, "Чем короче полоса, тем меньше RMSE. Снижение рассчитано относительно "
             "прогноза нулевого изменения. Горизонтальные шкалы различаются.", color=INK,
             fontsize=11., weight="bold")
    fig.text(.036, .229, "Компактный прогноз использует X и логиты обеих моделей. Вариант с порядком "
             "добавляет один признак. Ансамбль усредняет компактный и квадратичный прогнозы.",
             fontsize=10.9, color=MUTED)
    _rule(fig, .036, .964, .187)
    fig.text(.036, .104, f"{changes} из 192", color=ORANGE, fontsize=22., weight="bold")
    fig.text(.036, .054, "историй со сменой знака R", color=INK, fontsize=11., weight="bold")
    fig.text(.265, .111, "В сценариях far и joint признаки совпадают. Прогноз каждого метода "
             "остался прежним.", color=INK, fontsize=11.6, weight="bold")
    fig.text(.265, .055, "В joint изменилась зависимость риска от признаков. По одним X "
             "такую перемену обнаружить нельзя.", color=MUTED, fontsize=11.3)
    fig.savefig(folder / "warnings.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path("results/050"))
    plot(cli.parse_args().out)
