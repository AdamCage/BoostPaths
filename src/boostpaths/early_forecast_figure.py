"""045. Compare sealed forecasts of the change in relative expected Log Loss."""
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

LABELS = {"order": "С учётом порядка", "plugin": "По вероятности события",
          "base": "Без учёта порядка", "shuffle": "После перестановки",
          "zero": "Нулевой прогноз", "weighted": "Перевзвешивание"}
COLORS = {"order": ORANGE, "plugin": TEAL}
LIMITS = (-.0165, .0255)


def read(folder):
    manifest = json.loads((folder / "manifest.json").read_bytes())

    def checked(filename):
        path = folder / filename
        if manifest["stage"] != 45 or sha256(path.read_bytes()).hexdigest() != manifest["files"][filename]:
            raise ValueError(f"{filename} differs from the 045 manifest")
        with path.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def far(filename):
        rows = [r for r in checked(filename) if r["horizon"] == "far"]
        keys = {(w, i) for w in ("consumer", "business", "proxy") for i in range(32)}
        table = {(r["world"], int(r["rep"])): r for r in rows}
        if len(rows) != len(keys) or table.keys() != keys:
            raise ValueError("Expected 96 paired histories")
        return table

    forecasts, targets = far("forecasts.csv"), far("targets.csv")
    for k, row in targets.items():
        if any(forecasts[k][s] != row[s] for s in ("free", "conservative", "test_x", "target_x")):
            raise ValueError("Forecast and target refer to different models or cohorts")
        if float(row["expected"]) != float(row["expected_holdout"]) - float(row["expected_test"]):
            raise ValueError("Relative risk difference changed")
    truth = np.array([float(row["expected"]) for row in targets.values()])
    errors = {r["method"]: r for r in checked("errors.csv")
              if (r["source"], r["horizon"], r["world"]) == ("expected", "far", "all")}
    scores = {m: float(errors[m]["rmse"]) for m in LABELS}
    points = {}
    for m in LABELS:
        columns = [f"shuffle{i}" for i in range(8)] if m == "shuffle" else [m]
        z = np.array([[float(forecasts[k][name]) for name in columns] for k in targets])
        # The shuffle control averages squared errors over the eight refits.
        np.testing.assert_allclose(np.sqrt(np.mean((z - truth[:, None])**2)), scores[m],
                                   atol=1e-14, rtol=0.)
        if m in COLORS:
            points[m] = z[:, 0]
    tests = [r for r in checked("criteria.csv") if r["source"] == "expected"]
    if len(tests) != 10 or any(int(r["passed"]) != (float(r["upper"]) < 0) for r in tests):
        raise ValueError("Inconsistent simultaneous decision bounds")
    return truth, points, scores, sum(int(r["passed"]) for r in tests)


def scatter(fig, x, method, truth, prediction):
    width = .245
    height = width * fig.get_figwidth() / fig.get_figheight()
    ax = fig.add_axes((x, .299, width, height))
    ticks = [-.01, 0., .01, .02]
    if min(truth.min(), prediction.min()) < LIMITS[0] or max(truth.max(), prediction.max()) > LIMITS[1]:
        raise ValueError("A forecast or target lies outside the shared plot limits")
    ax.set(xlim=LIMITS, ylim=LIMITS, xticks=ticks, yticks=ticks, aspect="equal")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, labelsize=10, labelcolor=MUTED)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(FuncFormatter(
            lambda v, _: _number(v, 2).replace("-", "−") if v else "0"))
    ax.set_axisbelow(True)
    ax.grid(color=GRID, linewidth=.85)
    ax.axhline(0, color="#93AABD", lw=1.05)
    ax.axvline(0, color="#93AABD", lw=1.05)
    ax.plot(LIMITS, LIMITS, ls=(0, (4, 3)), lw=1.5, color=INK)
    ax.scatter(truth, prediction, s=43, c=COLORS[method], alpha=.79, edgecolors="white",
               linewidths=.65, zorder=3)
    ax.set_xlabel("Истинное R", fontsize=11, color=MUTED, labelpad=8)
    ax.set_ylabel("Прогноз R", fontsize=11, color=MUTED, labelpad=6)
    fig.text(x, .81, LABELS[method], fontsize=14.1, color=COLORS[method], weight="bold")
    matches = int(np.sum(np.sign(prediction) == np.sign(truth)))
    fig.text(x, .767, f"Знак совпал в {matches} из {len(truth)} историй", color=MUTED, fontsize=11)


def comparison(fig, scores, passed):
    x = .692
    fig.text(x, .81, "Ошибка прогноза R", fontsize=14.1, weight="bold", color=INK)
    fig.text(x, .767, "Чем меньше RMSE, тем точнее прогноз", color=MUTED, fontsize=10.4)
    ax = fig.add_axes((x, .267, .278, .463))
    ax.set(xlim=(0., 1.), ylim=(6, 0))
    ax.set_axis_off()
    for j, method in enumerate(sorted(scores, key=scores.get)):
        color = COLORS.get(method, INK)
        weight = "bold" if method in COLORS else "normal"
        ax.text(0, j+.26, LABELS[method], va="center", color=color, weight=weight, fontsize=10.8)
        ax.text(1., j+.26, _number(scores[method], 6), ha="right", va="center",
                color=color, fontsize=10.8, weight="bold")
        ax.barh(j+.61, 1, height=.15, color="#EEF3F7")
        ax.barh(j+.61, scores[method] / max(scores.values()), height=.15,
                color=COLORS.get(method, "#9AB0C2"))
    fig.text(x, .209, "Выполнено условий протокола", fontsize=11, color=INK, weight="bold")
    fig.text(.97, .209, f"{passed} из 10", ha="right", fontsize=11, color=ORANGE, weight="bold")


def plot(folder=Path("results/045")):
    truth, points, scores, passed = read(folder)
    fig = plt.figure(figsize=(16.6, 9.25), facecolor="white")
    fig.text(.035, .924, "Учёт порядка деревьев не улучшил прогноз изменения разрыва в потерях",
             fontsize=20.7, weight="bold", color=INK)
    fig.text(.036, .872, "Опыт 045   •   96 независимых историй   •   Сдвиг долговой нагрузки на 1,25 "
             "в сценарии far   •   Прогнозы зафиксированы до получения исходов", fontsize=11.4, color=MUTED)
    for x, method in zip((.073, .384), COLORS, strict=True):
        scatter(fig, x, method, truth, points[method])
    comparison(fig, scores, passed)
    fig.text(.036, .169, "R — изменение разности ожидаемых Log Loss между свободной и консервативной "
             "моделями от Test до far.", fontsize=11.5, weight="bold", color=INK)
    weaker = int((truth > 0).sum())
    fig.text(.036, .125, f"При R > 0 свободная модель теряет позиции относительно консервативной. "
             f"Это произошло в {weaker} из {len(truth)} историй. Пунктир показывает точный прогноз.",
             color=MUTED, fontsize=10.8)
    fig.text(.036, .081, "Порог для метода с учётом порядка — снижение RMSE минимум на 5% и на 0,0001 "
             "относительно каждого из пяти контролей. Проверены десять одновременных верхних границ.",
             fontsize=10.4, color=MUTED)
    fig.text(.036, .038, "Для перестановок усреднены квадраты ошибок восьми повторов. "
             "Вероятность события оценивает модель, обученная на прошлых данных.",
             fontsize=10.4, color=MUTED)
    fig.savefig(folder / "prediction.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path("results/045"))
    plot(cli.parse_args().out)
