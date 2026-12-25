"""Reproduce the two descriptive paired contrasts in the 027 report."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

INK, GRAY, LINE = "#162F49", "#465F76", "#DDE6EE"
GREEN, BLUE = "#00766D", "#3A5897"


def plot():
    folder = Path("results/027")
    raw = (folder / "summary.json").read_bytes()
    manifest = json.loads((folder / "manifest.json").read_bytes())
    if hashlib.sha256(raw).hexdigest() != manifest["files"]["summary.json"]:
        raise ValueError("Check the 027 summary")
    data = json.loads(raw)
    fig = plt.figure(figsize=(12, 6.1))
    fig.text(.04, .91, "История сглаживает траектории при обоих правилах роста",
             fontsize=18, weight="bold", color=INK)
    fig.text(.04, .84, "Сравнение history с zero при одинаковом штрафе. "
             "В обеих панелях отрицательная разность означает уменьшение показателя.",
             color=GRAY, fontsize=10.4)
    for j, (metric, label, factor, limits, ticks) in enumerate((
        ("curvature", "Кривизна на обучении", 1, (-.055, .004), [-.05, -.04, -.03, -.02, -.01, 0]),
        ("expected", "Ожидаемый Log Loss на тесте, × 1 000", 1000, (-.75, 2.2),
         [-.5, 0, .5, 1., 1.5, 2.])
    )):
        ax = fig.add_axes([.1 + .48*j, .30, .36, .41])
        ax.set_title(label, fontsize=12, weight="bold", color=INK, loc="left", pad=14)
        ax.set(xticks=range(3), xticklabels=["4", "8", "16"], yticks=ticks,
               ylim=limits, xlim=(-.28, 2.28))
        ax.set_xlabel("Бюджет листьев", color=GRAY, labelpad=8)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.set_facecolor("white")
        ax.axvspan(.79, 1.21, color="#F1F5F8", linewidth=0.)
        ax.grid(axis="y", color=LINE, linewidth=.9)
        ax.axhline(0., color=GRAY, linewidth=1.1)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))
        ax.tick_params(length=0, pad=6, labelsize=10, labelcolor=GRAY)
        for growth, color, marker in (("leaf", GREEN, "o"), ("depth", BLUE, "s")):
            values = [data[k][growth] for k in ("4", "8", "16")]
            y = [factor*(v["history"][metric] - v["zero"][metric]) for v in values]
            ax.plot(range(3), y, marker=marker, lw=2.2, ms=7, color=color,
                    mfc="white" if growth == "depth" else color, mew=1.7,
                    linestyle="--" if growth == "depth" else "-")
    fig.text(.04, .144, "●   По максимальной выгоде", color=GREEN, weight="bold", size=10.8)
    fig.text(.37, .144, "□   Сначала меньшая глубина", color=BLUE, weight="bold", size=10.8)
    fig.text(.704, .144, "Серым выделен основной бюджет", color=GRAY, size=10.1)
    fig.text(.04, .065, "Средние по 144 парным историям. При восьми листьях интервал для "
             "разности эффектов на тесте включает ноль.", color=GRAY, size=10.1)
    fig.savefig(folder / "priority-growth.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot()
