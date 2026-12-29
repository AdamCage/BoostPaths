"""Two figures from the archived summary tables. No data fetching or model fitting."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter

HERE = Path(__file__).resolve().parent
BLUE = "#153F66"
TEAL = "#007D73"
CLAY = "#B94B2D"
INK = "#132E44"
GRAY = "#506879"
GRID = "#D9E3E9"
BAND = "#EFF4F7"
W = 980
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.unicode_minus": True,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def number(x, digits=2, sign=False):
    return (
        format(x, ("+" if sign else "") + f".{digits}f")
        .replace("-", "−")
        .replace(".", ",")
    )


def label(fig, x, y, s, size=11, color=INK, bold=False, align="left"):
    h = fig.get_figheight() * 100
    return fig.text(
        x / W,
        1 - y / h,
        s,
        fontsize=size,
        color=color,
        ha=align,
        va="center",
        fontweight="bold" if bold else "normal",
    )


def stripe(fig, y, dy):
    h = fig.get_figheight() * 100
    fig.add_artist(
        Rectangle(
            (18 / W, 1 - (y + dy) / h),
            (W - 36) / W,
            dy / h,
            transform=fig.transFigure,
            fc=BAND,
            ec="none",
            zorder=-1,
        )
    )


def mark(fig, x, y, c, marker, style="-", lw=1.8):
    h = fig.get_figheight() * 100
    fig.add_artist(
        Line2D(
            np.array([x - 16, x, x + 16]) / W,
            [1 - y / h] * 3,
            transform=fig.transFigure,
            color=c,
            linestyle=style,
            lw=lw,
            marker=marker,
            markersize=6.5,
            markevery=[1],
            markeredgewidth=0.7,
            markeredgecolor="white",
        )
    )


def evidence():
    data = pd.read_csv(HERE / "effects.csv")
    mask = (
        (data.metric == "loss")
        & (data.target == "PairGate")
        & data.series.isin(["real", "extra", "extra_cat"])
    )
    tbl = data.loc[mask].set_index(["series", "panel", "other"])
    assert tbl.index.is_unique
    layout = [
        (
            "real",
            "Исходные деления",
            (4, 6),
            [
                "Gate",
                "CatCVx3",
                "CatCV",
                "Tied",
                "FreshGate",
                "GreedyGate",
                "RandomGate",
            ],
        ),
        (
            "extra",
            "Дополнительные деления",
            (6, 6),
            [
                "Gate",
                "ShortGate",
                "DoubleGate",
                "Gate6",
                "Tied",
                "FreshGate",
                "GreedyGate",
                "RandomGate",
            ],
        ),
        ("extra_cat", "Из них первые два", (2, 2), ["Gate", "CatCVx3"]),
    ]
    step, band, y = 28, 31, 166
    h = (
        y
        + len(layout) * (band + 10)
        + sum(len(rows) for _, _, _, rows in layout) * step
        + 56
    )
    fig = plt.figure(figsize=(W / 100, h / 100), dpi=100)
    label(fig, 26, 30, "Как меняется Log Loss у PairGate", 19.5, INK, True)
    label(
        fig,
        26,
        62,
        "PairGate минус контроль, × 1 000. Отрицательная разность в пользу PairGate.",
        12,
        GRAY,
    )
    mark(fig, 43, 98, BLUE, "D")
    label(fig, 71, 98, "Первичные сравнения, 97,5%", 11.3, BLUE, True)
    mark(fig, 391, 98, TEAL, "o")
    label(fig, 418, 98, "Разведочные сравнения, 95%", 11.3, TEAL, True)
    label(fig, 948, 98, "128 меток", 11.3, GRAY, False, "right")
    label(fig, 27, 135, "Контроль", 11.6, INK, True)
    panels = [("dev", 42, 195, 498, 551), ("new", 12, 592, 895, 949)]
    for _, n, left, right, value in panels:
        label(
            fig,
            (left + right) / 2,
            130,
            f"{n} задач" if n == 12 else "42 задачи",
            12.3,
            INK,
            True,
            "center",
        )
        label(fig, value, 148, "Δ", 11.4, GRAY, True, "right")
    xmin, xmax = -17.5, 2.5
    ticks = [-15, -10, -5, 0]
    for series, title, repeats, models in layout:
        stripe(fig, y, band)
        label(fig, 27, y + band / 2, title, 10.8, INK, True)
        top = y + band + 4
        bottom = top + len(models) * step
        for k, m in enumerate(models):
            label(fig, 27, top + (k + 0.5) * step, m.replace("x3", " ×3"), 11.2)
        for j, (panel, n, left, right, value) in enumerate(panels):
            count = repeats[j]
            label(
                fig,
                (left + right) / 2,
                y + band / 2,
                f"{count} " + ("повторов" if count == 6 else "повтора"),
                10.6,
                GRAY,
                False,
                "center",
            )
            ax = fig.add_axes(
                [left / W, 1 - bottom / h, (right - left) / W, (bottom - top) / h]
            )
            ax.set(xlim=(xmin, xmax), ylim=(len(models), 0), yticks=[], xticks=ticks)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: number(x, 0)))
            ax.tick_params(
                axis="x",
                labelsize=10.4,
                pad=(27 if series == "real" else 4),
                labeltop=series == "real",
                labelbottom=series == "extra_cat",
            )
            ax.set_axisbelow(True)
            ax.grid(axis="x", color=GRID, lw=0.85)
            ax.axvline(0, color=CLAY, lw=1.08, zorder=1)
            for k, m in enumerate(models):
                cy = k + 0.5
                key = (series, panel, m)
                if key == ("real", "new", "CatCVx3"):
                    assert key not in tbl.index
                    ax.text(
                        -8,
                        cy,
                        "Нет расчёта",
                        fontsize=10.3,
                        ha="center",
                        va="center",
                        color=GRAY,
                        bbox={"fc": "white", "ec": "none", "pad": 1},
                    )
                    continue
                row = tbl.loc[key]
                primary = bool(row.primary)
                assert primary == (
                    series == "real" and panel == "dev" and m in {"Gate", "CatCVx3"}
                )
                assert (
                    row.level == (0.975 if primary else 0.95)
                    and row.n == n
                    and row.repeats == count
                )
                lo, d, hi = 1000 * row[["lo", "estimate", "hi"]].to_numpy(dtype=float)
                assert xmin < lo < d < hi < xmax
                c = BLUE if primary else TEAL
                ax.plot([lo, hi], [cy, cy], color=c, lw=1.9, solid_capstyle="round")
                ax.plot([lo, hi], [cy, cy], "|", color=c, ms=6.5, mew=1.3)
                ax.plot(
                    d,
                    cy,
                    marker="D" if primary else "o",
                    ms=6.5 if primary else 6,
                    color=c,
                    mec="white",
                    mew=0.55,
                )
                label(
                    fig,
                    value,
                    top + cy * step,
                    number(d, 2, True),
                    11,
                    c,
                    primary,
                    "right",
                )
        y = bottom + 6
    label(
        fig,
        27,
        h - 18,
        "Интервалы по задачам. На каждой задаче сначала усреднены повторы.",
        10.8,
        GRAY,
    )
    return fig


STYLES = {
    # Underlying path, colour, marker, line, width, size.
    "Joint": ("coverage", TEAL, "o", "-", 2.55, 7),
    "Fresh": ("fresh", CLAY, "s", "-", 2, 8.5),
    "Greedy": ("greedy", BLUE, "^", "--", 1.75, 6.1),
    "Gate": (None, "#606B7A", "D", ":", 1.8, 6),
}


def mechanism():
    h = 772
    fig = plt.figure(figsize=(W / 100, h / 100), dpi=100)
    means = pd.read_csv(HERE / "sim_means.csv")
    paths = pd.read_csv(HERE / "path_means.csv")
    pairs = pd.read_csv(HERE / "sim_effects.csv")
    means = means.query('series=="sim" and B==128')
    paths = paths.query('series=="sim" and B==128')
    pairs = pairs.query(
        'series=="sim" and B==128 and p==128 and metric=="loss" and target=="Joint" and other=="Fresh"'
    )
    ps = [4, 12, 48, 128]
    label(
        fig, 26, 31, "Поиск взаимодействия при росте числа признаков", 19.1, INK, True
    )
    label(
        fig,
        26,
        63,
        "Два значимых признака, остальные шумовые. 128 меток и 64 повтора в каждой точке.",
        11.8,
        GRAY,
    )
    for x, (model, (_, c, marker, ls, lw, _)) in zip(
        [45, 198, 353, 521], STYLES.items(), strict=True
    ):
        mark(fig, x, 100, c, marker, ls, lw)
        label(fig, x + 27, 100, model, 11.6, c, True)
    label(fig, 944, 100, "Gate показан только для потери", 10.9, GRAY, False, "right")
    stripe(fig, 127, 37)
    centers = [273, 736]
    for cx, text in zip(centers, ["XOR", "Смена знака (switch)"], strict=True):
        label(fig, cx, 145, text, 12.2, INK, True, "center")
    label(
        fig, 26, 188, "Доля деревьев, выбравших оба значимых признака", 11.6, INK, True
    )
    label(fig, 26, 409, "Средняя Log Loss на тесте", 11.6, INK, True)
    for cx, law in zip(centers, ["xor", "switch"], strict=True):
        for metric, top, bottom in [("true_pair", 208, 363), ("loss", 432, 609)]:
            is_hit = metric == "true_pair"
            source = paths if is_hit else means
            ax = fig.add_axes(
                [(cx - 189) / W, 1 - bottom / h, 378 / W, (bottom - top) / h]
            )
            ax.set_xscale("log", base=2)
            ax.set_xlim(3.55, 146)
            ax.set_xticks(ps, labels=[str(p) for p in ps])
            ax.xaxis.set_minor_locator(FixedLocator([]))
            ax.set_ylim((-0.025, 0.555) if is_hit else (0.546, 0.718))
            yticks = [0, 0.25, 0.5] if is_hit else [0.55, 0.60, 0.65, 0.70]
            ax.set_yticks(
                yticks,
                labels=[
                    number(y * 100, 0) + "%" if is_hit else number(y) for y in yticks
                ],
            )
            ax.set_axisbelow(True)
            ax.tick_params(labelsize=10.8, pad=6)
            ax.grid(axis="y", color=GRID, lw=0.95)
            ax.grid(axis="x", color="#E9EFF2", lw=0.72)
            for model in ["Gate", "Fresh", "Greedy", "Joint"]:
                policy, c, marker, style, lw, ms = STYLES[model]
                if is_hit and policy is None:
                    continue
                key = policy if is_hit else model
                y = (
                    source[(source.model == key) & (source.law == law)]
                    .set_index("p")
                    .loc[ps]
                )
                assert y.index.is_unique
                if not is_hit:
                    assert y.n.eq(64).all()
                vals = y[metric].to_numpy()
                ax.plot(
                    ps,
                    vals,
                    color=c,
                    lw=lw,
                    ls=style,
                    marker=marker,
                    ms=ms,
                    mec="white",
                    mew=0.75,
                )
                if model == "Joint":
                    x = 119
                    s = (
                        number(vals[-1] * 100, 1) + "%"
                        if is_hit
                        else number(vals[-1], 3)
                    )
                    ax.annotate(
                        s,
                        (x, vals[-1]),
                        xytext=(-3, 14 if is_hit else -20),
                        textcoords="offset points",
                        ha="right",
                        color=c,
                        fontsize=11.2,
                        fontweight="bold",
                        bbox={"fc": "white", "ec": "none", "pad": 0.7},
                    )
        row = pairs[pairs.law == law].squeeze()
        assert row.n == 64 and row.level == 0.95
        s = f"{number(row.estimate, 3, True)}   [{number(row.lo, 3, True)}, {number(row.hi, 3, True)}]"
        label(fig, cx, 744, s, 12.8, BLUE, True, "center")
    label(
        fig,
        W / 2,
        658,
        "Число признаков, логарифмическая шкала",
        11.2,
        GRAY,
        False,
        "center",
    )
    stripe(fig, 684, 83)
    label(
        fig,
        W / 2,
        706,
        "Разность Log Loss при 128 признаках, Joint минус Fresh, 95% интервал",
        11.3,
        INK,
        True,
        "center",
    )
    return fig


if __name__ == "__main__":
    for factory in (evidence, mechanism):
        f = factory()
        f.savefig(
            HERE / f"{factory.__name__}.png", dpi=200, metadata={"Software": None}
        )
        plt.close(f)
