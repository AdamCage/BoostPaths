"""049. Chart integrated MSE on 048 and the separate replay of 047 from aggregates."""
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

from .temporal_figure import INK, MUTED, GRID, BLUE, ORANGE, TEAL, _number

METHODS = ("base", "order", "base_strong", "order_strong")
LEVELS = (150, 1500)


def read(folder):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    for name in ("summary.json", "levels.csv", "original.csv", "redraws.csv.gz"):
        if manifest["stage"] != 49 or sha256((folder / name).read_bytes()).hexdigest() != manifest["files"][name]:
            raise ValueError(f"{name} differs from the 049 manifest")

    def rows(name):
        with (gzip.open if name.endswith(".gz") else open)(
                folder / name, "rt", encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    summary = json.loads((folder / "summary.json").read_bytes())
    selected = [r for r in rows("levels.csv") if r["horizon"] == "far" and r["method"] in METHODS]
    parts = {(int(r["diag_n"]), r["method"]):
             [float(r[k]) for k in ("squared_bias", "variance", "expected_mse")] for r in selected}
    if len(parts) != len(selected) or len(parts) != 8 or summary["histories"] != 288:
        raise ValueError("Incomplete 048 comparison")
    values = np.array([parts[n, m] for n in LEVELS for m in METHODS])
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Invalid MSE components")
    np.testing.assert_allclose(values[:, :2].sum(axis=1), values[:, 2], rtol=0., atol=1e-14)

    original, redraws = rows("original.csv"), rows("redraws.csv.gz")
    replay = summary["supplement047"]
    if (len(original) != 96 or len({(r["world"], r["rep"]) for r in original}) != 96
            or [int(r["draw"]) for r in redraws] != list(range(10000))):
        raise ValueError("Incomplete 047 replay")
    actual = [np.sqrt(np.mean([float(r[k + "_observed_mse"]) for r in original]))
              for k in ("base", "order")]
    observed = actual[0] - actual[1]
    gains = np.array([float(r["gain"]) for r in redraws])
    if (not np.isfinite(gains).all() or observed != replay["observed_gain"]
            or np.count_nonzero(gains >= observed) != replay["at_least_original"]
            or len(gains) != replay["redraws"]):
        raise ValueError("Replay does not match the published summary")
    np.testing.assert_array_equal(gains, [float(r["base"]) - float(r["order"]) for r in redraws])
    return values, gains, observed


def _line(fig, x0, x1, y):
    fig.add_artist(plt.Line2D([x0, x1], [y, y], transform=fig.transFigure, color=GRID, lw=.9))


def _bars(fig, values):
    fig.text(.035, .797, "Из чего складывается ошибка прогноза", color=INK,
             fontsize=15.1, weight="bold")
    fig.text(.036, .751, "288 историй опыта 048. Среднее по восьми сочетаниям остальных размеров.",
             color=MUTED, fontsize=11.)
    fig.text(.036, .701, "B²   Квадрат смещения", color=BLUE, fontsize=11.4, weight="bold")
    fig.text(.245, .701, "V   Дисперсия из-за случайности меток", color=TEAL,
             fontsize=11.4, weight="bold")
    cols = (.061, .115, .151, .427, .477, .528)
    colors = (BLUE, TEAL, INK)
    for x, label, color in zip(cols, ("Строк", "λ", "Прогноз", "B²", "V", "MSE"),
                               (MUTED, MUTED, MUTED, *colors), strict=True):
        fig.text(x, .64, label, color=color, fontsize=11.1, weight="bold",
                 ha="left" if label == "Прогноз" else "center")
    fig.text(.314, .64, "Средняя MSE × 10⁶", fontsize=11., color=MUTED, ha="center")
    _line(fig, .036, .552, .624)
    values = values * 1e6
    y = np.array([.59, .546, .488, .444, .368, .324, .266, .222])
    ax = fig.add_axes((.227, .193, .174, .427))
    ax.set(xlim=(0., values[:, 2].max()*1.04), ylim=(.193, .62), yticks=[])
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    ax.tick_params(length=0., pad=5, labelsize=10., labelcolor=MUTED)
    ax.grid(axis="x", color=GRID, lw=.85)
    ax.barh(y, values[:, 0], color=BLUE, height=.028)
    ax.barh(y, values[:, 1], left=values[:, 0], color=TEAL, height=.028)
    _line(fig, .036, .552, .406)
    for i, size in enumerate(("150", "1 500")):
        fig.text(cols[0], y[4*i:4*i+4].mean(), size, va="center", ha="center",
                 fontsize=12.3, weight="bold", color=INK)
    for i, label in enumerate(("0,05", "0,5") * 2):
        fig.text(cols[1], y[2*i:2*i+2].mean(), label, va="center", ha="center",
                 color=INK, fontsize=11.7)
    for i, (row, pos) in enumerate(zip(values, y, strict=True)):
        fig.text(cols[2], pos, ("База", "С порядком")[i % 2], va="center", color=INK, fontsize=10.9)
        for x, value, color in zip(cols[3:], row, colors, strict=True):
            fig.text(x, pos, _number(value, 2), color=color, ha="center", va="center",
                     fontsize=11.2, weight="bold" if color == INK else "normal")


def _histogram(fig, gains, observed):
    fig.text(.593, .797, "Повторная проверка выигрыша G", color=INK, fontsize=15.1, weight="bold")
    fig.text(.594, .751, "96 историй опыта 047. Бюджет 1 000 строк, из них 150 для диагностики.",
             color=MUTED, fontsize=10.9)
    fig.text(.594, .701, "G = RMSE базы − RMSE с порядком", color=INK, fontsize=11.4, weight="bold")
    fig.text(.594, .645, "Число повторов", color=MUTED, fontsize=10.8)
    ax = fig.add_axes((.623, .244, .337, .378))
    # Put the original gain exactly on a bin boundary, so each colored bin is
    # wholly in the tail. Retain all redraws and use the same width throughout.
    width = np.ptp(gains) / 42.
    left = min(-1, int(np.floor((gains.min() - observed) / width)))
    right = max(1, int(np.ceil((gains.max() - observed) / width)))
    edges = observed + width * np.arange(left, right + 1)
    counts, _ = np.histogram(gains, bins=edges)
    tail = edges[:-1] >= observed
    exceed = np.count_nonzero(gains >= observed)
    if counts.sum() != len(gains) or counts[tail].sum() != exceed:
        raise ValueError("Histogram would misrepresent the replay count")
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda x, _: _number(x, 4).replace("-", "−") if x else "0"))
    ax.tick_params(length=0., labelcolor=MUTED, labelsize=10.1, pad=6)
    ax.grid(axis="y", color=GRID, lw=.85)
    ax.set(xlim=(edges[0] - width, edges[-1] + width), ylim=(0, counts.max()*1.18))
    ax.bar(edges[:-1] + width/2, counts, width=.94*width, color=np.where(tail, ORANGE, "#7091C9"))
    ax.axvline(0., ymax=.88, color=INK, lw=1.1, ls=(0, (3, 3)))
    ax.axvline(observed, color=ORANGE, lw=1.9)
    ax.annotate("Исходное G = " + ("+" if observed > 0 else "") + _number(observed, 6), xy=(observed, .945),
                xycoords=("data", "axes fraction"), xytext=(-7, 0), textcoords="offset points",
                ha="right", va="center", fontsize=11., color=ORANGE, weight="bold")
    rate = _number(exceed * 100. / len(gains), 2)
    fig.text(.594, .161, f"G не ниже исходного в {exceed} из 10 000 повторов ({rate}%)",
             fontsize=12.2, weight="bold", color=ORANGE)


def plot(folder=Path("results/049")):
    values, gains, observed = read(folder)
    fig = plt.figure(figsize=(16.9, 9.5), facecolor="white")
    fig.text(.035, .932, "Как случайность меток влияет на оценку пользы порядка деревьев",
             fontsize=20.5, color=INK, weight="bold")
    fig.text(.036, .876, "Опыт 049   •   На дальнем горизонте фиксируем модели, признаки и изменение разности "
             "ожидаемых потерь. Меняем только исходы в диагностической выборке.",
             color=MUTED, fontsize=11.4)
    _bars(fig, values)
    _histogram(fig, gains, observed)
    _line(fig, .036, .964, .126)
    fig.text(.036, .077, "Слева указаны размер диагностической выборки и коэффициент регуляризации λ.",
             color=INK, fontsize=11.1)
    fig.text(.036, .036, "MSE = B² + V. Все три величины умножены на 10⁶ и округлены по отдельности.",
             color=MUTED, fontsize=10.8)
    positive = _number(np.mean(gains > 0) * 100., 2)
    mean = _number(gains.mean(), 6).replace("-", "−")
    fig.text(.594, .077, f"Средний G = {mean}. В {positive}% повторов G > 0.", color=INK, fontsize=11.1)
    fig.text(.594, .036, "Частота относится к тем же 96 историям и не служит p-значением.",
             color=MUTED, fontsize=10.8)
    fig.savefig(folder / "noise.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path("results/049"))
    plot(cli.parse_args().out)
