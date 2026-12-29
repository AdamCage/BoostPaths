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


def axes(f, rect, title, labels, ticks):
    ax = f.add_axes(rect)
    ax.axvline(0, color=INK, lw=1.2)
    ax.grid(axis="x", color="#dce8f0")
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.set_yticks(range(len(labels)), labels, fontsize=11)
    ax.tick_params(axis="both", colors=INK, length=0, pad=8)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(label))
    ax.set_title(title, loc="left", color=INK, fontsize=12, weight="bold", pad=14)
    for i in range(0, len(labels), 2):
        ax.axhspan(i - 0.5, i + 0.5, color="#f1f6f9", zorder=-1)
    return ax


def point(ax, row, i, color=BLUE):
    ax.plot(
        [row.lo * 1000, row.hi * 1000],
        [i, i],
        color=color,
        lw=2.7,
        solid_capstyle="round",
    )
    ax.scatter(1000 * row.estimate, i, color=color, s=64, edgecolor="white", zorder=4)


def forest():
    f = headline(
        "Устойчивость к группировке задач",
        "Log Loss Pursuit минус соперник, × 1 000. Слева от нуля лучше Pursuit.",
    )
    a = pd.read_csv(HERE / "transfer_audit.csv").set_index(["scope", "other"])
    b = pd.read_csv(HERE / "transfer_blocks.csv").set_index(["partition", "other"])
    labs = [
        "98 таблиц",
        "74 группы",
        "36 групп",
        "27 групп",
        "52 из 067",
        "46 из 068",
        "17 реестров",
    ]
    for k, method in enumerate(["Gate", "CatWide"]):
        ax = axes(
            f,
            [0.205 + k * 0.405, 0.19, 0.35, 0.535],
            method,
            labs if not k else [""] * len(labs),
            [-10, -5, 0, 5],
        )
        ax.set_xlim(-12.2, 5.6)
        for i, key in enumerate(
            [
                "all",
                "family_mean",
                "domains",
                "groups",
                "prior52",
                "late46",
                "registry17",
            ]
        ):
            line = (b if key in ("groups", "domains") else a).loc[(key, method)]
            point(ax, line, i, BLUE if i < 4 else "#597c93")
    f.text(
        0.045,
        0.043,
        "Показаны 97,5% интервалы. Первые две строки заданы как основные проверки, остальные — дополнительные.",
        color=GRAY,
        fontsize=10.1,
    )
    return f


def simulated():
    f = headline(
        "Что добавляет повторный поиск",
        "Новые искусственные задачи. Разность ожидаемой Log Loss × 1 000. Слева от нуля лучше Pursuit.",
    )
    data = (
        pd.read_csv(HERE / "laws_summary.csv").query("B==0").set_index(["law", "other"])
    )
    names = [
        "Шум",
        "Сумма эффектов",
        "Гладкая пара",
        "Три пары",
        "Смешанный",
        "Среднее",
    ]
    for j, k in enumerate(["Off", "Force"]):
        ax = axes(
            f,
            [0.225 + 0.395 * j, 0.19, 0.336, 0.535],
            "Без повтора" if k == "Off" else "Всегда полный вес",
            names if not j else [""] * 6,
            [-50, -25, 0] if not j else [-20, 0, 20, 40],
        )
        ax.set_xlim((-56, 9) if not j else (-27, 50))
        for i, law in enumerate(["noise", "main", "smooth", "multi", "mixed", "all"]):
            r = data.loc[(law, k)]
            point(ax, r, i, BLUE if r.estimate < 0 else RUST)
    f.text(
        0.045,
        0.043,
        "Интервалы 95% по 12 матрицам. Среднее при равном весе пяти законов, два размера обучения и две перестановки.",
        color=GRAY,
        fontsize=10,
    )
    return f


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    for name, plot in [("comparison", forest), ("controlled", simulated)]:
        path = HERE / (name + ".png")
        stream = BytesIO()
        plot().savefig(stream, format="png", metadata={"Software": "BoostPaths 070"})
        if args.check:
            assert path.read_bytes() == stream.getvalue()
        else:
            path.write_bytes(stream.getvalue())
