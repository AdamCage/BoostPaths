"""064b. PrefixPair forest plots from archived effects. No training or timings."""

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent
PANELS = [
    ("dev", 42, "42 задачи", "Разработка"),
    ("new", 12, "12 задач", "Прежняя группа"),
    ("external", 13, "13 задач", "Прежняя группа"),
    ("further", 12, "12 новых", "Первая проверка"),
]
RIVALS = ["Gate", "GateFull", "CatPath", "CatFull"]
COMPONENTS = [
    ("AutoPair", "AutoPair (Gate 512)"),
    ("Fresh", "Без памяти (Fresh)"),
    ("NoPairs", "Без пар"),
    ("NoKernel", "Без ядра"),
]
WIDTH, HEIGHT, DPI = 960, 814, 100


def archived(tag):
    return pd.concat(
        [pd.read_csv(ROOT / f"{stem}_{tag}.csv") for stem in ("prefix", "further")],
        ignore_index=True,
    )


def verify(table):
    assert table.index.is_unique
    np.testing.assert_allclose(
        table.estimate, table.target_mean - table.other_mean, atol=2e-14
    )
    np.testing.assert_allclose(table.estimate, (table.lo + table.hi) * 0.5, atol=2e-14)
    assert (table.lo < table.hi).all()


def read():
    f = archived("effects")
    frame = f.query(
        "B==0 and metric=='loss' and rule=='cpu1000' and scope in ['normal','strict']"
    )
    effects = frame.set_index(["panel", "other", "scope"])
    verify(effects)
    assert len(effects) == 32
    for panel, size, *_ in PANELS:
        for other in RIVALS:
            for scope in ("normal", "strict"):
                item = effects.loc[(panel, other, scope)]
                primary = (
                    panel == "dev"
                    and scope == "normal"
                    and other in ("Gate", "CatPath")
                )
                assert item.primary == primary
                assert item.level == (0.975 if primary else 0.95)
                if scope == "strict":
                    assert (
                        2 <= item.n <= size and item.cpu_x_ms <= item.cpu_y_ms + 1e-10
                    )
                else:
                    assert item.n == size and item.splits == 12 * size
    # Keep the sample-size caption in sync with all departures from full panels.
    reduced = {
        (panel, rival): int(effects.loc[(panel, rival, "strict"), "n"])
        for panel, size, *_ in PANELS
        for rival in RIVALS
        if effects.loc[(panel, rival, "strict"), "n"] != size
    }
    assert reduced == {
        ("dev", "GateFull"): 38,
        ("new", "GateFull"): 11,
        ("dev", "CatPath"): 41,
        ("dev", "CatFull"): 41,
    }
    part = archived("parts_effects")
    chosen = [label for label, _ in COMPONENTS]
    ablation = part[(part.B == 0) & part.other.isin(chosen)].set_index(
        ["panel", "other"]
    )
    verify(ablation)
    assert len(ablation) == 16 and ablation.level.eq(0.95).all()
    for panel, size, *_ in PANELS:
        assert ablation.loc[panel].n.eq(size).all()
    return effects, ablation


def fmt(x):
    return f"{x:+.2f}".replace(".", ",").replace("-", "−")


def render(data, parts):
    fig = Figure(figsize=(WIDTH / DPI, HEIGHT / DPI), dpi=DPI, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.axis("off")
    dark, gray, line = "#112D43", "#445E70", "#D7E2EA"
    blue, orange = "#10568A", "#AF4D0A"
    colors = [blue, orange]

    def text(x, y, label, size=13, color=dark, bold=False, align="left"):
        ax.text(
            x,
            y,
            label,
            ha=align,
            va="center",
            family="DejaVu Sans",
            color=color,
            fontsize=size * 72 / DPI,
            fontweight="bold" if bold else "normal",
            zorder=5,
        )

    def bar(x0, y0, x1, y1, color=line, width=1):
        ax.plot(
            [x0, x1],
            [y0, y1],
            linewidth=width * 72 / DPI,
            color=color,
            solid_capstyle="butt",
            zorder=2,
        )

    def dot(x, y, kind, crosses=False):
        ax.plot(
            x,
            y,
            linestyle="none",
            marker=("o", "D")[kind],
            markersize=[6, 5.6][kind],
            markeredgewidth=1.35 if crosses else 0,
            markeredgecolor=colors[kind],
            markerfacecolor="white" if crosses else colors[kind],
            zorder=4,
        )

    text(22, 28, "PrefixPair при лимите 1 CPU-с на обучение", 24, bold=True)
    text(
        23,
        58,
        "Разность Log Loss в тысячных  ·  PrefixPair минус соперник  ·  64 и 128 меток с равным весом",
        14,
        gray,
    )
    bar(22, 79, 938, 79)
    dot(27, 102, 0)
    text(40, 102, "Основная оценка", 14, blue, True)
    dot(212, 102, 1)
    text(225, 102, "Строгая оценка", 14, orange, True)
    dot(380, 102, 0, True)
    dot(394, 102, 1, True)
    text(407, 102, "Интервал включает 0", 13, gray)
    text(
        938,
        102,
        "← Лучше PrefixPair    |    Лучше соперник →",
        14,
        dark,
        True,
        "right",
    )
    rows = [215 + i * 68 for i in range(4)]
    positions = [158 + j * 198 for j in range(4)]
    for y, (_, _, label, detail) in zip(rows, PANELS, strict=True):
        text(22, y - 10, label, 15, bold=True)
        text(22, y + 12, detail, 12, gray)
        bar(22, y + 34, 938, y + 34)
    bar(22, 181, 938, 181)
    scales = [
        (-11, 4, [-10, -5, 0, 3]),
        (-51, 14, [-45, -30, -15, 0, 12]),
        (-37, 10, [-30, -20, -10, 0, 8]),
        (-74, 20, [-60, -40, -20, 0, 16]),
    ]
    for x, other, (low, high, ticks) in zip(positions, RIVALS, scales, strict=True):

        def pos(k, x0=x, left=low, right=high):
            return x0 + 126 * (k - left) / (right - left)

        text(x + 88, 137, other, 16, bold=True, align="center")
        for tick in ticks:
            label = f"{tick:+d}" if tick else "0"
            text(pos(tick), 163, label.replace("-", "−"), 12, gray, tick == 0, "center")
            bar(
                pos(tick),
                182,
                pos(tick),
                453,
                "#859AAB" if tick == 0 else "#E9EFF2",
                1.3 if tick == 0 else 0.9,
            )
        for y, (panel, *_) in zip(rows, PANELS, strict=True):
            for j, scope in enumerate(("normal", "strict")):
                item = data.loc[(panel, other, scope)]
                lo, m, hi = 1000 * np.array([item.lo, item.estimate, item.hi])
                if not low <= lo <= hi <= high:
                    raise ValueError(f"{panel} {other} outside scale {lo:g}, {hi:g}")
                h = y - 12 + 24 * j
                bar(pos(lo), h, pos(hi), h, colors[j], 1.9)
                bar(pos(lo), h - 3, pos(lo), h + 3, colors[j], 1.3)
                bar(pos(hi), h - 3, pos(hi), h + 3, colors[j], 1.3)
                dot(pos(m), h, j, lo <= 0 <= hi)
                text(x + 181, h, fmt(m), 13, colors[j], True, "right")
                if item.primary:
                    text(x + 182, h - 4, "*", 13, blue, True)
    text(
        22,
        475,
        "* Интервалы по задачам 97,5% для двух основных сравнений на 42 задачах, остальные 95%. Шкалы различаются.",
        13,
        gray,
    )
    text(
        22,
        498,
        "Строгое сравнение исключает опоздания. На каждом делении PrefixPair расходует не больше CPU, чем соперник.",
        13,
        gray,
    )
    text(
        22,
        521,
        "В строгом срезе для GateFull осталось 38 из 42 и 11 из 12 прежних задач, для CatPath и CatFull — по 41 из 42.",
        13,
        gray,
    )
    bar(22, 544, 938, 544)
    text(22, 571, "Что меняется при отключении частей модели", 19, bold=True)
    text(938, 571, "Один запуск без лимита времени", 14, gray, False, "right")
    text(
        22,
        597,
        "PrefixPair минус указанный вариант  ·  оценка и 95% интервал в тысячных Log Loss",
        13,
        gray,
    )
    for i, (_, _, label, detail) in enumerate(PANELS):
        x = 286 + 185 * i
        text(x, 625, label, 14, bold=True, align="center")
    bar(22, 642, 938, 642)
    for j, (other, name) in enumerate(COMPONENTS):
        y = 659 + 29 * j
        text(22, y, name, 13, dark, True)
        for i, (panel, *_) in enumerate(PANELS):
            x = 286 + 185 * i
            item = parts.loc[(panel, other)]
            lo, m, hi = 1000 * np.array([item.lo, item.estimate, item.hi])
            if hi < 0 or lo > 0:
                fill = "#E4F2EF" if hi < 0 else "#FBEBDD"
                ax.add_patch(Rectangle((x - 90, y - 12), 180, 24, fc=fill, lw=0))
            text(x - 41, y, fmt(m), 12.8, dark, True, "right")
            text(x + 22, y, f"[{fmt(lo)} … {fmt(hi)}]", 11.8, gray, align="center")
    text(
        22,
        782,
        "Для отключения пар и ядра сохраняли выбранную смесь Gate и заново оценивали остальные коэффициенты.",
        13,
        gray,
    )
    stream = BytesIO()
    canvas.print_png(stream, metadata={"Software": "boostpaths 064b"})
    return stream.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    f, g = read()
    output = render(f, g)
    dest = ROOT / "prefix_figure.png"
    if args.check:
        assert dest.read_bytes() == output
    else:
        dest.write_bytes(output)
