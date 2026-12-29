"""Two matched views of the complete and mechanism-specific results."""

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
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
        "52 знакомые задачи вне пилота. Разность Log Loss × 1 000. Слева от нуля лучше BlendPairBoost.",
    )
    data = pd.read_csv(HERE / "transfer_effects.csv").query(
        "panel=='all' and rule=='cpu' and scope=='normal' and metric=='loss'"
    )
    names = [
        "Gate",
        "GateFull",
        "CatWide",
        "CatPath",
        "Signal",
        "Off",
        "Fresh",
        "Always",
    ]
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


def widths():
    f = headline(
        "Может ли алгоритм пропустить явную пару?",
        "Бинарный XOR с 10% ошибок. Одни и те же строки и ответы, меняется лишь число лишних признаков.",
    )
    data = pd.read_csv(HERE / "width_summary.csv").query("law=='xor'")
    for j, b in enumerate((64, 128)):
        q = data[data.B == b].sort_values("p")
        x = np.arange(len(q))
        ax = f.add_axes([0.097 + j * 0.47, 0.278, 0.374, 0.442])
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dce8f0")
        ax.tick_params(axis="both", length=0, pad=6, colors=INK)
        ax.set_ylim(-0.70, 0.47)
        ax.axhline(0, color=INK, linewidth=1.1)
        ax.plot(x, q.exact / b, "o-", color=BLUE, lw=2.3, ms=7)
        ax.plot(x, q.h / b, "s--", color=RUST, lw=2.3, ms=6)
        ax.set_xticks(x, q.p, fontsize=11)
        ax.set_yticks([-0.6, -0.4, -0.2, 0, 0.2, 0.4])
        ax.yaxis.set_major_formatter(FuncFormatter(label))
        ax.set_title(
            f"{b} меток", loc="left", color=INK, fontsize=13, weight="bold", pad=10
        )
        ax.set_xlabel("Всего признаков", color=GRAY, labelpad=9, fontsize=10)
    f.text(
        0.07,
        0.123,
        "●   Фактическое снижение потери",
        color=BLUE,
        fontsize=11.3,
        weight="bold",
    )
    f.text(
        0.54,
        0.123,
        "■   Нижняя граница для полного шага",
        color=RUST,
        fontsize=11.3,
        weight="bold",
    )
    f.text(
        0.045,
        0.043,
        "Суммы на отложенных блоках на одну доступную метку, среднее по 48 историям. Выше нуля лучше.",
        color=GRAY,
        fontsize=10.3,
    )
    return f


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    for name, plot in [("comparison", forest), ("widths", widths)]:
        path = HERE / (name + ".png")
        stream = BytesIO()
        plot().savefig(stream, format="png", metadata={"Software": "BoostPaths 067"})
        if args.check:
            assert path.read_bytes() == stream.getvalue()
        else:
            path.write_bytes(stream.getvalue())
