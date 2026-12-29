"""Visual comparison of development and external tasks, with separate scales."""

from pathlib import Path

import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
INK = "#143047"
GRAY = "#486379"
COLORS = ("#12698B", "#B84920")
GROUPS = (
    ("Gate", "GateFull", "CatPath", "CatWide"),
    ("DirectFresh", "DirectAlways", "DirectOff"),
)


def draw():
    fig = Figure(figsize=(10.4, 6.65), dpi=140, facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(
        0.048,
        0.93,
        "На новых задачах преимущество не подтвердилось",
        fontsize=15,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.048,
        0.875,
        "Разность Log Loss × 1 000. Слева от нуля лучше DecisionPairBoost.",
        fontsize=12,
        color=GRAY,
    )
    for i, (name, panel, top) in enumerate(
        [
            ("known", "all", "93 знакомые задачи  ·  1 CPU-с"),
            ("openwide", "empirical", "13 новых задач  ·  3 CPU-с"),
        ]
    ):
        z = (
            pd.read_csv(HERE / (name + "_effects.csv"))
            .query(
                "scope=='normal' and rule=='cpu' and metric=='loss' and B==0 and panel==@panel"
            )
            .set_index("other")
        )
        x0 = 0.185 + 0.416 * i
        fig.text(x0, 0.785, top, color=COLORS[i], weight="bold", fontsize=12)
        for k, rivals in enumerate(GROUPS):
            ax = fig.add_axes(
                (x0, 0.483 if k == 0 else 0.161, 0.348, 0.265 if k == 0 else 0.202)
            )
            ax.axvline(0, color=INK, lw=1)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#DEE7EC", linewidth=0.8)
            ax.set_xlim((-23, 8) if k == 0 else (-0.85, 0.85))
            ax.set_xticks(
                [-20, -15, -10, -5, 0, 5] if k == 0 else [-0.8, -0.4, 0, 0.4, 0.8]
            )
            ax.xaxis.set_major_formatter(
                FuncFormatter(
                    lambda x, pos: f"{x:g}".replace("-", "−").replace(".", ",")
                )
            )
            ax.set_ylim(len(rivals) - 0.5, -0.5)
            ax.set_yticks(
                range(len(rivals)), labels=rivals if i == 0 else [""] * len(rivals)
            )
            ax.tick_params(length=0, pad=9, labelsize=10, colors=GRAY)
            ax.spines[:].set_visible(False)
            for j, rival in enumerate(rivals):
                row = z.loc[rival]
                a, b, c = 1000 * row[["lo", "estimate", "hi"]]
                if j % 2 == 0:
                    ax.axhspan(j - 0.5, j + 0.5, facecolor="#F2F7F9", zorder=-1)
                ax.errorbar(
                    b,
                    j,
                    xerr=[[b - a], [c - b]],
                    color=COLORS[i],
                    lw=2.1,
                    marker="D" if row.primary else "o",
                    ms=7.6 if row.primary else 5.7,
                    capsize=4,
                )
    fig.text(
        0.048,
        0.052,
        "Ромб — основные сравнения, 97,5%. Круг — дополнительные, 95%. Внизу шкала увеличена.",
        color=GRAY,
        fontsize=10.4,
    )
    fig.savefig(HERE / "comparison.png")


if __name__ == "__main__":
    draw()
