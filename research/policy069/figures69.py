"""Two matched views of the complete and mechanism-specific results."""

import argparse
from io import BytesIO
from pathlib import Path

import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
BLUE = "#106899"
RUST = "#B54320"
INK = "#123049"
GRAY = "#50677B"


def draw(size):
    f = Figure(figsize=size, dpi=130, facecolor="white")
    FigureCanvasAgg(f)
    return f


def label(tick, *_):
    return f"{tick:g}".replace("-", "−").replace(".", ",")


def headline(title, caption):
    f = draw((10.4, 6.3))
    f.text(0.045, 0.918, title, fontsize=17, color=INK, weight="bold")
    f.text(0.045, 0.858, caption, fontsize=11.2, color=GRAY)
    return f


def forest():
    f = headline(
        "Результат при одинаковом времени обучения",
        "98 знакомых задач вне пилота. Разность Log Loss × 1 000. Слева от нуля лучше Probe.",
    )
    data = pd.read_csv(HERE / "transfer_effects.csv").query(
        "panel=='all' and rule=='cpu' and scope=='normal' and metric=='loss'"
    )
    names = ["Gate", "CatWide", "Blend", "Off", "Smooth", "Force", "Fresh", "Always"]
    s = data[data.B == 0].set_index("other").loc[names]
    ax = f.add_axes([0.172, 0.163, 0.573, 0.595])
    ax.axvline(0, color=INK, lw=1)
    ax.grid(axis="x", color="#dce8f0")
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.set_yticks(range(len(names)), names, fontsize=11)
    ax.tick_params(axis="both", colors=INK, length=0, pad=8)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.xaxis.set_major_formatter(FuncFormatter(label))
    ax.set_title(
        "Среднее и интервал по задачам", loc="left", color=GRAY, fontsize=11, pad=11
    )
    for x0, b in ((0.809, 64), (0.919, 128)):
        f.text(x0, 0.775, f"{b} меток", ha="center", color=GRAY, fontsize=11)
        for i, k in enumerate(names):
            value = data[(data.B == b) & (data.other == k)].estimate.item() * 1000
            f.text(
                x0,
                0.758 - 0.595 * (i + 0.5) / 8,
                label(round(value, 3 if abs(value) < 0.01 else 2))
                if abs(value) >= 0.0005
                else "≈ 0",
                ha="center",
                va="center",
                fontsize=11,
                color=BLUE if value < 0 else RUST,
            )
    for i, r in enumerate(s.itertuples()):
        color = BLUE if r.primary else "#5F818F"
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color="#f1f6f9", zorder=-1)
        ax.plot(
            [1000 * r.lo, 1000 * r.hi],
            [i, i],
            lw=3.0,
            color=color,
            solid_capstyle="round",
        )
        ax.scatter(1000 * r.estimate, i, s=68, edgecolor="white", color=color, zorder=4)
    f.text(
        0.045,
        0.046,
        "Интервалы 97,5% для Gate и CatWide, 95% для остальных. Справа оценки для каждого размера.",
        color=GRAY,
        fontsize=10.4,
    )
    return f


def controlled():
    f = headline(
        "Когда помогает второй проход",
        "18 матриц признаков. Ниже нуля лучше Probe. Усреднены оба размера и оба способа отбора строк.",
    )
    raw = pd.read_csv(HERE / "sim_summary.csv").query("B==0 and balanced==-1")
    names = ["noise", "main", "weak", "mixed", "strong"]
    labels = [
        "Шум",
        "Сумма\nэффектов",
        "Слабая\nпара",
        "Смесь",
        "Сильная\nпара",
    ]
    vals = raw.pivot(index="law", columns="other", values="estimate").loc[names] * 1000
    for i, prefix in enumerate([("Off", "Force"), ("Gate", "CatWide")]):
        ax = f.add_axes([0.088 + 0.493 * i, 0.217, 0.378, 0.458])
        ax.set_ylim(-188, 63)
        ax.axhline(0, color=INK, lw=1.1)
        ax.grid(axis="y", color="#dce8f0")
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.set_xticks(range(len(labels)), labels, fontsize=9.5)
        ax.tick_params(axis="both", colors=INK, length=0, pad=6)
        ax.yaxis.set_major_formatter(FuncFormatter(label))
        for j, k in enumerate(prefix):
            ax.bar(
                [z + (j - 0.5) * 0.36 for z in range(len(labels))],
                vals[k],
                width=0.32,
                color=[BLUE, RUST][j],
                label=k,
            )
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.015),
            frameon=False,
            ncol=2,
            fontsize=11,
        )
    f.text(
        0.045,
        0.041,
        "Разность ожидаемой Log Loss × 1 000 при равном лимите CPU. Результаты относятся к заданным законам отклика.",
        color=GRAY,
        fontsize=10,
    )
    return f


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    for name, plot in [("comparison", forest), ("controlled", controlled)]:
        path = HERE / (name + ".png")
        stream = BytesIO()
        plot().savefig(stream, format="png", metadata={"Software": "BoostPaths 069"})
        if args.check:
            assert path.read_bytes() == stream.getvalue()
        else:
            path.write_bytes(stream.getvalue())
