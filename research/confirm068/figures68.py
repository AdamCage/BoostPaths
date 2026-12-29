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
        "46 новых задач. Разность Log Loss × 1 000. Слева от нуля лучше BlendPairBoost.",
    )
    data = pd.read_csv(HERE / "external_effects.csv").query(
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


def families():
    names = {
        "education": "Образование",
        "population": "Население",
        "online": "Пользователи сети",
        "wildlife": "Животные",
        "plants": "Растения",
        "parks": "Парки",
        "labour": "Занятость",
        "restaurants": "Общепит и торговля",
        "justice": "Правосудие",
        "chemistry": "Химия",
        "retail": "Одежда",
        "media": "Социальные сети",
        "service": "Служба поддержки",
        "industry": "Шахта",
        "weather": "Состояние воздуха",
        "water": "Гидросооружения",
        "buildings": "Здания",
        "care": "Детские учреждения",
        "streets": "Улицы",
        "municipal": "Опросы горожан",
        "polls": "FiveThirtyEight",
        "games": "Матчи NFL",
    }
    raw = pd.read_csv(HERE / "external_blocks.csv").query(
        "B==0 and other in ['Gate','CatWide']"
    )
    delta = 1000 * raw.pivot(index="family", columns="other", values="delta")
    assert set(delta.index) == set(names)
    counts = raw.groupby("family").tasks.first()
    order = delta.mean(axis=1).sort_values().index
    f = draw((10.4, 9.3))
    f.text(
        0.045,
        0.941,
        "Насколько результат зависит от темы",
        fontsize=17,
        color=INK,
        weight="bold",
    )
    f.text(
        0.045,
        0.899,
        "Разность Log Loss × 1 000 по группам. Отрицательные значения означают выигрыш Blend.",
        fontsize=11.2,
        color=GRAY,
    )
    f.text(0.045, 0.851, "Группа", fontsize=10, color=GRAY)
    f.text(0.345, 0.851, "Задач", ha="right", fontsize=10, color=GRAY)
    ax = f.add_axes([0.38, 0.103, 0.58, 0.725])
    ax.axvline(0, color=INK, lw=1)
    ax.grid(axis="x", color="#dce8f0")
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.set_yticks([])
    ax.tick_params(axis="x", colors=INK, length=0, pad=8)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.xaxis.set_major_formatter(FuncFormatter(label))
    for i, k in enumerate(order):
        y = 0.828 - 0.725 * (i + 0.5) / len(order)
        f.text(0.045, y, names[k], va="center", fontsize=10.4, color=INK)
        f.text(
            0.345, y, str(counts[k]), ha="right", va="center", fontsize=10.4, color=GRAY
        )
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color="#f1f6f9", zorder=-1)
        ax.plot(
            delta.loc[k, ["Gate", "CatWide"]].values, [i, i], color="#a5b7c2", lw=1.5
        )
    for k, color, marker in (("Gate", BLUE, "o"), ("CatWide", RUST, "D")):
        ax.scatter(
            delta.loc[order, k],
            range(len(order)),
            s=43,
            marker=marker,
            edgecolor="white",
            color=color,
            zorder=3,
            label=k,
        )
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        frameon=False,
        ncol=2,
        fontsize=10.7,
    )
    f.text(
        0.045,
        0.026,
        "Внутри группы таблицы равновесны. Одиночная задача не характеризует всю область.",
        color=GRAY,
        fontsize=10.3,
    )
    return f


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    for name, plot in [("comparison", forest), ("families", families)]:
        path = HERE / (name + ".png")
        stream = BytesIO()
        plot().savefig(stream, format="png", metadata={"Software": "BoostPaths 068"})
        if args.check:
            assert path.read_bytes() == stream.getvalue()
        else:
            path.write_bytes(stream.getvalue())
