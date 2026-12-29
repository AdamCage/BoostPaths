"""064. Three-panel strict comparison from archived CPU effects only."""

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent
SURVEYS = (
    ("dev", 42, "42 задачи разработки"),
    ("new", 12, "12 известных задач"),
    ("external", 13, "13 внешних задач"),
)
RIVALS = ("Gate", "GateFull", "CatFast", "CatFull")
WIDTH, HEIGHT, DPI = 960, 588, 100


def read_effects():
    """B=0 is the per-task average over both label budgets in analysis64.py."""
    data = pd.concat(
        [pd.read_csv(ROOT / f"{name}_effects.csv") for name in ("cpu", "external")],
        ignore_index=True,
    )
    table = data.query(
        "rule == 'cpu1000' and scope == 'strict' and metric == 'loss' and B == 0"
    ).set_index(["panel", "other"])
    assert table.index.is_unique
    keys = [(panel, other) for panel, _, _ in SURVEYS for other in RIVALS]
    assert set(table.index) == set(keys)
    assert table.level.eq(0.95).all() and not table.primary.any()
    np.testing.assert_allclose(
        table.target_mean - table.other_mean, table.estimate, atol=2e-14
    )
    np.testing.assert_allclose((table.lo + table.hi) / 2, table.estimate, atol=2e-14)
    assert (table.lo < table.hi).all()
    # Split-level matching is enforced upstream. Check the stored aggregates.
    assert (table.cpu_x_ms <= table.cpu_y_ms + 1e-10).all()
    assert (table.cpu_y_ms <= 1000).all()
    for panel, size, _ in SURVEYS:
        rows = table.loc[panel]
        assert rows.n.between(2, size).all()
        assert rows.splits.between(2 * rows.n, 12 * size).all()
    return table.loc[keys]


def fmt(value):
    return f"{value:+.2f}".replace(".", ",").replace("-", "−")


def render(table):
    fig = Figure(figsize=(WIDTH / DPI, HEIGHT / DPI), dpi=DPI, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.axis("off")
    ink, sub, rule = "#112D43", "#445E70", "#D7E2EA"
    blue, orange = "#095B89", "#AD4D11"

    def label(x, y, s, size=13, color=ink, bold=False, align="left"):
        ax.text(
            x,
            y,
            s,
            ha=align,
            va="center",
            family="DejaVu Sans",
            color=color,
            fontsize=size * 72 / DPI,
            fontweight="bold" if bold else "normal",
            zorder=5,
        )

    def bar(x0, y0, x1, y1, color=rule, width=1):
        ax.plot(
            [x0, x1],
            [y0, y1],
            linewidth=width * 72 / DPI,
            color=color,
            solid_capstyle="butt",
            zorder=2,
        )

    label(22, 28, "AutoPair при лимите 1 CPU-с на обучение", 24, bold=True)
    label(
        23,
        59,
        "AutoPair минус соперник  ·  разность Log Loss в тысячных  ·  64 и 128 меток с равным весом",
        14,
        sub,
    )
    bar(22, 80, 938, 80)
    label(22, 103, "←  Левее нуля лучше AutoPair", 14, blue, True)
    label(938, 103, "Правее нуля лучше соперник  →", 14, orange, True, "right")
    label(480, 103, "Номинальные 95% интервалы", 14, sub, True, "center")
    for x in (324, 636):
        bar(x, 126, x, 480)
    for j, (panel, _, title) in enumerate(SURVEYS):
        start = 22 + j * 312
        mid = start + 146
        label(mid, 143, title, 17, bold=True, align="center")
        bar(start, 161, start + 292, 161)
        for group, scale in enumerate((1, 6)):
            top = 184 + group * 161
            left = start + 8

            def pos(value, k=scale, origin=left):
                return origin + (value / k + 11) * 18.4

            for tick in (-10, -5, 0, 3):
                x = pos(tick * scale)
                tag = (
                    str(tick * scale).replace("-", "−")
                    if tick <= 0
                    else f"+{tick * scale}"
                )
                label(x, top + 116, tag, 12, sub, tick == 0, "center")
            for level in (0, 1):
                rival = RIVALS[2 * group + level]
                row = table.loc[(panel, rival)]
                lo, center, hi = 1000 * np.array([row.lo, row.estimate, row.hi])
                assert -11 * scale < lo <= center <= hi < 4 * scale
                y = top + level * 56
                color = blue if center < 0 else orange
                label(start + 1, y, rival, 14, bold=True)
                label(start + 72, y, f"n={int(row.n)}", 12, sub)
                label(start + 165, y, fmt(center), 13.5, color, True, "right")
                label(
                    start + 292, y, f"[{fmt(lo)} … {fmt(hi)}]", 12, sub, align="right"
                )
                h = y + 27
                ax.add_patch(
                    Rectangle((left, h - 10), pos(0) - left, 20, fc="#F0F6FA", lw=0)
                )
                ax.add_patch(
                    Rectangle(
                        (pos(0), h - 10),
                        pos(4 * scale) - pos(0),
                        20,
                        fc="#FBF3EE",
                        lw=0,
                    )
                )
                for tick in (-10, -5, 0, 3):
                    x = pos(tick * scale)
                    bar(
                        x,
                        h - 10,
                        x,
                        h + 10,
                        "#73899A" if tick == 0 else rule,
                        1.3 if tick == 0 else 1,
                    )
                bar(pos(lo), h, pos(hi), h, color, 2)
                for edge in (lo, hi):
                    bar(pos(edge), h - 4, pos(edge), h + 4, color, 1.5)
                ax.plot(
                    pos(center),
                    h,
                    marker="o",
                    markersize=6.2,
                    markeredgecolor=color,
                    markeredgewidth=1.5,
                    markerfacecolor="white" if lo <= 0 <= hi else color,
                    zorder=4,
                )
            if group == 0:
                bar(start, top + 138, start + 292, top + 138)
    bar(22, 487, 938, 487)
    label(22, 508, "Шкала Gate увеличена в 6 раз.", 14, bold=True)
    label(
        292,
        508,
        "Пустой кружок — интервал включает ноль.  n — число задач в сравнении.",
        13,
        sub,
    )
    label(
        22,
        534,
        "В режиме strict исключены превышения лимита. На каждом делении AutoPair затратил не больше времени CPU,",
        13,
        sub,
    )
    label(
        22,
        555,
        "чем соперник. Сначала усреднены деления для каждого числа меток, затем оба средних по каждой задаче.",
        13,
        sub,
    )
    stream = BytesIO()
    canvas.print_png(stream, metadata={"Software": "boostpaths 064"})
    return stream.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check", action="store_true", help="verify the PNG with this Matplotlib build"
    )
    args = parser.parse_args()
    effects = read_effects()
    print(
        effects[["n", "splits", "estimate", "lo", "hi", "cpu_x_ms", "cpu_y_ms"]]
        .round(6)
        .to_string()
    )
    content = render(effects)
    dest = ROOT / "performance.png"
    if args.check:
        assert dest.read_bytes() == content
    else:
        dest.write_bytes(content)
