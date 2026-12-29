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


def label(x, pos=None):
    return f"{x:g}".replace("-", "−").replace(".", ",")


def setup(ax, labels):
    ax.yaxis.set_ticks(range(len(labels)), labels=labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.tick_params(length=0, pad=8, colors=GRAY, labelsize=10)
    ax.axvline(0, color=INK, lw=1)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#D8E4EB", lw=0.8)
    ax.spines[:].set_visible(False)
    ax.xaxis.set_major_formatter(FuncFormatter(label))
    for j in range(0, len(labels), 2):
        ax.axhspan(j - 0.5, j + 0.5, facecolor="#F1F6F9", zorder=-1)


def forest():
    f = draw((10.4, 6.6))
    f.text(
        0.045,
        0.93,
        "Как изменяется Log Loss при том же лимите CPU",
        color=INK,
        fontsize=17,
        weight="bold",
    )
    f.text(
        0.045,
        0.871,
        "Разность × 1 000. Слева от нуля лучше SignalPairBoost.",
        color=GRAY,
        fontsize=12,
    )
    studies = []
    for i, tag in enumerate(["transfer", "external"]):
        z = (
            pd.read_csv(HERE / (tag + "_effects.csv"))
            .query(
                "metric=='loss' and panel=='all' and rule=='cpu' and scope=='normal' and B==0"
            )
            .set_index("other")
        )
        studies.append(z)
        n = z.n.iloc[0]
        f.text(
            0.18 + 0.417 * i,
            0.784,
            f"{n} знакомых задач" if i == 0 else f"{n} новых задач",
            color=[BLUE, RUST][i],
            fontsize=13,
            weight="bold",
        )
    for section, rivals in enumerate(
        [
            ["Gate", "GateFull", "CatWide", "CatPath"],
            ["Fresh", "Always", "Off", "Decision"],
        ]
    ):
        bounds = pd.concat([q.loc[rivals, ["lo", "hi"]] for q in studies]) * 1000
        left, right = min(0.0, bounds.lo.min()), max(0.0, bounds.hi.max())
        pad = (right - left) * 0.08
        for i, z in enumerate(studies):
            ax = f.add_axes(
                [0.18 + 0.417 * i, 0.487 if not section else 0.137, 0.363, 0.26]
            )
            setup(ax, rivals if not i else [""] * len(rivals))
            ax.set_xlim(left - pad, right + pad)
            ax.locator_params(axis="x", nbins=6)
            for j, name in enumerate(rivals):
                row = z.loc[name]
                l, m, h = row[["lo", "estimate", "hi"]] * 1000
                ax.errorbar(
                    m,
                    j,
                    xerr=[[m - l], [h - m]],
                    capsize=3.5,
                    color=[BLUE, RUST][i],
                    marker="D" if row.primary else "o",
                    lw=2,
                    ms=6.4,
                )
    f.text(
        0.045,
        0.036,
        "Ромб — основные сравнения, 97,5%. Круг — дополнительные, 95%. Внизу шкала увеличена.",
        color=GRAY,
        fontsize=10.4,
    )
    return f


def tasks():
    z = (
        pd.read_csv(HERE / "external_tasks.csv")
        .query("metric=='loss' and scope=='normal' and B==0 and rule=='cpu'")
        .pivot(index="task", columns="other", values="delta")
        * 1000
    )
    z = z.sort_values("Gate")
    c = (
        pd.read_csv(HERE / "external_activity.csv")
        .query("B==0 and group!='all'")
        .set_index("group")
        .reindex(z.index)
    )
    f = draw((10.4, 7.3))
    f.text(
        0.04,
        0.933,
        "На каких задачах помогает вся модель",
        color=INK,
        weight="bold",
        fontsize=17,
    )
    f.text(
        0.04,
        0.88,
        "Разность Log Loss × 1 000. Слева от нуля лучше SignalPairBoost.",
        color=GRAY,
        fontsize=11.8,
    )
    ax = f.add_axes([0.17, 0.155, 0.605, 0.621])
    setup(ax, z.index.tolist())
    for i, other in enumerate(["Gate", "CatWide"]):
        y = np.arange(len(z)) + 0.135 * (2 * i - 1)
        color = [BLUE, RUST][i]
        ax.hlines(y, 0, z[other], color=color, lw=1.6)
        ax.scatter(z[other], y, color=color, s=32, marker=["o", "D"][i], label=other)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.005),
        ncol=2,
        frameon=False,
        borderaxespad=0,
        handlelength=1,
        fontsize=11,
    )
    tx = f.add_axes([0.792, 0.155, 0.17, 0.621])
    tx.set_ylim(ax.get_ylim())
    tx.set_xlim(0, 1)
    tx.axis("off")
    tx.set_title("Был повтор", color=INK, fontsize=11, loc="center", pad=10)
    for i, (_, r) in enumerate(c.iterrows()):
        tx.barh(i, 1.0, height=0.56, color="#ECF2F5")
        tx.barh(i, r.used / r.seeds, height=0.56, color="#86C7B5")
        tx.text(
            0.5,
            i,
            f"{int(r.used)} / {int(r.seeds)}",
            color=INK,
            va="center",
            ha="center",
            fontsize=9.8,
        )
    f.text(
        0.04,
        0.044,
        "Справа — число полных подгонок с внеплановым показом пары среди всех вошедших в ансамбль.",
        color=GRAY,
        fontsize=10.1,
    )
    return f


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    for name, plot in [("comparison", forest), ("sources", tasks)]:
        path = HERE / (name + ".png")
        stream = BytesIO()
        plot().savefig(stream, format="png", metadata={"Software": "BoostPaths 066"})
        if args.check:
            assert path.read_bytes() == stream.getvalue()
        else:
            path.write_bytes(stream.getvalue())
