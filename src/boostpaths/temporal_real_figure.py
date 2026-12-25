"""041. Calendar-window comparison for LightGBM profiles on two lending datasets."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

INK, MUTED, GRID = "#142F48", "#445D72", "#D8E3EB"
PROFILES = (("free", "#BB4D22", "o"), ("bounded", "#365FAC", "s"),
            ("conservative", "#00766E", "D"))
SOURCES = ("sba", "prosper")
DEFAULT = Path("results/041")


def _read(source):
    """Reconstruct T,V,E,H1,H2 using the frozen profile winners in each window."""
    data = {}
    with Path(source).open(newline="", encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            if r["method"] not in {p[0] for p in PROFILES}:
                continue
            key = r["source"], int(r["window"]), r["method"], r["horizon"]
            if key in data:
                raise ValueError(f"Duplicate LightGBM result: {key}")
            loss = np.array([float(r[k]) for k in ("train", "validation", "test", "holdout")])
            if not np.isfinite(loss).all() or (loss < 0.).any():
                raise ValueError("Missing or negative loss")
            np.testing.assert_allclose(loss[-1]-loss[2], float(r["future"]), atol=1e-12, rtol=0.)
            data[key] = loss
    panel = {}
    for name, count in zip(SOURCES, (14, 2), strict=True):
        periods = np.empty((count, 3, 5))
        for w in range(count):
            for j, (method, _, _) in enumerate(PROFILES):
                near = data.pop((name, w, method, "near"))
                far = data.pop((name, w, method, "far"))
                np.testing.assert_allclose(near[:3], far[:3], atol=1e-12, rtol=0.)
                periods[w, j, :4], periods[w, j, 4] = near, far[3]
        panel[name] = periods
    if data:
        raise ValueError("Unexpected source, window or horizon")
    return panel


def _number(value, digits, sign=False):
    if abs(value) < .5*10**(-digits):
        value = 0.
    text = f"{value:+.{digits}f}" if sign and value else f"{value:.{digits}f}"
    return text.replace(".", ",").replace("-", "−")


def _axes(fig, x, y, height, digits):
    ax = fig.add_axes((x, y, .389, height))
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=.9)
    ax.tick_params(length=0, pad=6, labelsize=10.4, labelcolor=MUTED)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: _number(y, digits)))
    return ax


def _periods(fig, x, name, periods):
    mean = periods.mean(axis=0)
    span = max(.001, float(np.ptp(mean)))
    ax = _axes(fig, x, .558, .187, 3)
    horizons = ("+1 год", "+2 года") if name == "sba" else ("+6 мес.", "+12 мес.")
    ax.set(xlim=(-.43, 4.43), ylim=(max(0., mean.min()-.12*span), mean.max()+.13*span),
           xticks=range(5), xticklabels=("Train", "Validation", "Test", *horizons))
    ax.axvspan(2.5, 4.43, color="#F1F6F9", lw=0., zorder=0)
    for i, (method, color, marker) in enumerate(PROFILES):
        # Slight horizontal dodge at the categorical positions distinguishes
        # coincident markers. Vertically all values remain on the actual scale.
        ax.plot(np.arange(5) + .063*(i-1), mean[i], color=color, lw=2., marker=marker,
                ms=6.2, markeredgecolor="white", markeredgewidth=.75, label=method)
        for j, value in enumerate(mean[i]):
            ax.text(j, -.258-.133*i, _number(value, 4), va="center", ha="center",
                    transform=ax.get_xaxis_transform(), fontsize=10.2, weight="bold", color=color)
        ax.plot(-.44, -.258-.133*i, marker=marker, markersize=6.2, color=color,
                transform=ax.get_xaxis_transform(), clip_on=False)
    return ax


def _windows(fig, x, name, periods):
    changes = periods[:, [0, 2], 4] - periods[:, [0, 2], 2]
    minimum, maximum = min(0., changes.min()), max(0., changes.max())
    span = max(.001, maximum-minimum)
    yearly = name == "sba"
    ax = _axes(fig, x, .145, .192, 3 if span < .05 else 2)
    ax.yaxis.set_major_formatter(FuncFormatter(
        lambda y, _: _number(y, 3 if span < .05 else 2, sign=True)))
    labels = [str(y)[-2:] for y in range(2007, 2021)] if yearly else (
        "I полугодие 2011", "II полугодие 2011")
    position = np.arange(len(changes))
    ax.set(xlim=(-.54, len(position)-.46),
           ylim=(minimum-(.1 if yearly else .24)*span, maximum+(.12 if yearly else .24)*span),
           xticks=position, xticklabels=labels)
    ax.axhline(0., lw=1.1, color=MUTED, zorder=2)
    width = .34 if yearly else .28
    for j, (_, color, _) in enumerate((PROFILES[0], PROFILES[2])):
        xbars = position + (j-.5) * width * 1.15
        ax.bar(xbars, changes[:, j], width=width, color=color)
        if not yearly:
            for xbar, value in zip(xbars, changes[:, j], strict=True):
                direction = 1 if value >= 0. else -1
                ax.text(xbar, value+direction*.069*span, _number(value, 4, sign=True),
                        fontsize=10.1, color=color, weight="bold", ha="center", va="center")
    axis = "Год тестовых выдач, 2007–2020" if yearly else "Полугодие тестовых выдач"
    ax.set_xlabel(axis, color=MUTED, fontsize=10.5, labelpad=8)


def plot(source=DEFAULT/"windows.csv", output=DEFAULT/"credit.png"):
    panel = _read(source)
    fig = plt.figure(figsize=(13.6, 10.1), facecolor="white")
    fig.text(.037, .942, "Как менялся Log Loss на новых выдачах", color=INK,
             fontsize=20, weight="bold")
    fig.text(.038, .899, "Опыт 041  •  LightGBM  •  В каждом окне для каждого профиля "
             "выбран лучший из восьми запусков по валидации.", fontsize=11.2, color=MUTED)
    captions = (("SBA 7(a)   ·   14 годовых окон", "Списание за 24 месяца после выдачи"),
                ("Prosper   ·   2 полугодовых окна", "Закрытие со статусом Chargedoff или Defaulted за 12 месяцев"))
    for name, x, (title, caption) in zip(SOURCES, (.079, .564), captions, strict=True):
        fig.text(x, .835, title, fontsize=14.6, weight="bold", color=INK)
        fig.text(x, .802, caption, fontsize=10.9, color=MUTED)
        fig.text(x, .763, "Средний Log Loss по окнам", fontsize=11, color=INK, weight="bold")
        ax = _periods(fig, x, name, panel[name])
        horizon = "2 года" if name == "sba" else "12 месяцев"
        fig.text(x, .364, f"Изменение Log Loss через {horizon} после теста", color=INK,
                 fontsize=11.4, weight="bold")
        _windows(fig, x, name, panel[name])
    fig.legend(*ax.get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(.978, .983),
               ncol=3, frameon=False, handlelength=1.5, columnspacing=1.25, handletextpad=.45,
               labelcolor="linecolor", prop=dict(size=10.8, weight="bold"))
    fig.text(.038, .050, "Сверху окна имеют одинаковый вес. Серым выделены два будущих периода. "
             "Внизу положительная разность означает рост потерь.", color=MUTED, fontsize=10.3)
    fig.text(.038, .017, "Окна перекрываются во времени. У двух источников разные исходы, "
             "доли событий и шкалы графиков. Средние между источниками не объединяются.",
             color=MUTED, fontsize=10.3)
    output = Path(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=DEFAULT/"windows.csv")
    cli.add_argument("--out", type=Path, default=DEFAULT/"credit.png")
    args = cli.parse_args()
    plot(args.source, args.out)
