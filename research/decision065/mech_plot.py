"""Plot paired ablations of final DecisionPairBoost log loss from saved effects."""

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent
WIDTH, HEIGHT, DPI = 960, 676, 100
CONTROLS = [
    ("Permuted", "Разрешения перемешаны"),
    ("Always", "Повтор разрешён всегда"),
]
LAWS = [
    ("shift", "Смещение"),
    ("xor", "XOR"),
    ("switch", "Переключение"),
    ("three", "Среднее трёх"),
    ("step", "Ступень"),
    ("linear", "Линейный"),
    ("noise", "Шум"),
]
MARKS = [(64, -10, "o", "#176FA2"), (128, 10, "D", "#BA4A0B")]
TICKS = [-100, -20, -5, -1, 0, 1, 5]


def effects():
    table = pd.read_csv(ROOT / "mech_effects.csv")
    panel = table[table.design == "iid"].set_index(["law", "B"])
    assert panel.index.is_unique and len(panel) == 14 and panel.n.eq(32).all()
    for control, _ in CONTROLS:
        key = "d_" + control
        low, high = panel[key + "_low"], panel[key + "_high"]
        np.testing.assert_allclose(panel[key], panel.Auto - panel[control], atol=1e-14)
        np.testing.assert_allclose(panel[key], (low + high) / 2, atol=1e-14)
        assert np.all(low < high)
        assert low.min() * 1000 > TICKS[0] and high.max() * 1000 < TICKS[-1]
    return panel


def scale(value):
    """Asinh on the difference in thousandths, including on both CI endpoints."""
    a, b = np.arcsinh(np.array([TICKS[0], TICKS[-1]]) / 0.35)
    return (np.arcsinh(value / 0.35) - a) / (b - a)


def signed(value):
    digits = 3 if abs(value) < 0.01 else 2
    return f"{value:+.{digits}f}".replace("-", "−").replace(".", ",")


def render(panel):
    fig = Figure(figsize=(WIDTH / DPI, HEIGHT / DPI), dpi=DPI, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.axis("off")
    dark, muted, grid = "#102D43", "#456175", "#D7E2EA"

    def label(x, y, text, size=14, color=dark, bold=False, align="left"):
        ax.text(
            x,
            y,
            text,
            ha=align,
            va="center",
            color=color,
            family="DejaVu Sans",
            fontsize=size * 72 / DPI,
            fontweight="bold" if bold else "normal",
            zorder=5,
        )

    def line(x1, y1, x2, y2, color, width=1.0, z=1):
        ax.plot(
            [x1, x2],
            [y1, y2],
            color=color,
            lw=width * 72 / DPI,
            solid_capstyle="round",
            zorder=z,
        )

    def dot(x, y, marker, color):
        ax.plot(
            x,
            y,
            marker=marker,
            markersize=6.0,
            color=color,
            markeredgecolor="white",
            markeredgewidth=0.65,
            zorder=4,
        )

    label(22, 27, "Как выбор раунда для повтора меняет Log Loss", 25, bold=True)
    label(
        22,
        59,
        "DecisionPairBoost   ·   128 независимых признаков   ·   32 парные истории",
        15,
        muted,
    )
    for (n, _, marker, color), x in zip(MARKS, [700, 817], strict=True):
        dot(x, 58, marker, color)
        label(x + 13, 59, f"{n} меток", 15, color, True)

    line(22, 81, 938, 81, grid)
    label(22, 107, "Δ Log Loss × 10³", 15, bold=True)
    label(22, 130, "Auto минус контроль", 13, muted)
    rows = [182, 241, 300, 359, 433, 492, 551]
    ax.add_patch(
        Rectangle(
            (13, rows[3] - 29), 934, 58, facecolor="#E9F3F8", edgecolor="none", zorder=0
        )
    )
    for j, ((law, title), y) in enumerate(zip(LAWS, rows, strict=True)):
        label(22, y, title, 15, bold=law in ("shift", "three"))
        if j in (0, 1, 4, 5):
            line(22, y + 29.5, 938, y + 29.5, "#E4ECF2")
    line(554, 95, 554, 587, grid)

    for (control, caption), start in zip(CONTROLS, (181, 578), strict=True):
        end = start + 279
        key = "d_" + control
        label(start, 106, control, 18, bold=True)
        label(start, 130, caption, 14, muted)
        label(end + 80, 129, "Оценка", 13, muted, align="right")
        for tick in TICKS:
            x = start + scale(tick) * (end - start)
            zero = tick == 0
            line(x, 152, x, 579, dark if zero else grid, 1.6 if zero else 1)
            label(
                x,
                594,
                f"{tick:+d}".replace("-", "−") if tick else "0",
                13,
                dark if zero else muted,
                zero,
                "center",
            )
        for (law, _), y in zip(LAWS, rows, strict=True):
            for n, offset, marker, color in MARKS:
                row = panel.loc[law, n]
                estimate = 1000 * row[key]
                values = np.array(
                    [1000 * row[key + "_low"], estimate, 1000 * row[key + "_high"]]
                )
                left, center, right = start + scale(values) * (end - start)
                level = y + offset
                line(left, level, right, level, color, 2.2, 2)
                for x in (left, right):
                    line(x, level - 4.2, x, level + 4.2, color, 1.4, 2)
                dot(center, level, marker, color)
                label(
                    end + 80,
                    level,
                    signed(estimate),
                    14,
                    color,
                    law == "three",
                    "right",
                )
    line(22, 611, 938, 611, grid)
    label(
        22,
        632,
        "Слева от нуля лучше Auto, справа лучше контроль. Отрезки показывают номинальные 95% интервалы.",
        14,
        dark,
    )
    label(
        22,
        655,
        "Обе шкалы растянуты у нуля по функции asinh(Δ × 1 000 / 0,35). Среднее охватывает три верхних закона.",
        14,
        muted,
    )
    image = BytesIO()
    canvas.print_png(image, metadata={"Software": "boostpaths 065"})
    return image.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    path = ROOT / "mech_plot.png"
    image = render(effects())
    if parser.parse_args().check:
        assert path.read_bytes() == image
    else:
        path.write_bytes(image)
