"""Show all individual 064b replication effects, split into the two source panels."""

import argparse
from io import BytesIO

import pandas as pd
from analysis64 import D
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def render():
    z = pd.concat(
        [pd.read_csv(D / (panel + "_tasks.csv")) for panel in ("further", "third")]
    )
    data = (
        z.query("scope=='normal' and rule=='cpu1000' and B==0").pivot(
            index=["panel", "task"], columns="other", values="delta"
        )
        * 1000
    )
    assert data.shape == (26, 4)
    table = (
        pd.read_csv(D / "pooled.csv")
        .query(
            "panel=='transfer' and scope=='normal' and rule=='cpu1000' and B==0 and slice=='all'"
        )
        .set_index("other")
    )
    fig = Figure(figsize=(10.1, 8.35), dpi=120)
    FigureCanvasAgg(fig)
    blue, red, ink = "#00766b", "#bd512b", "#183149"

    def label(x, y, s, size=10, color=ink, weight="normal", ha="left"):
        fig.text(x, y, s, ha=ha, va="center", fontsize=size, color=color, weight=weight)

    label(0.04, 0.963, "Где PrefixPair снижает потери", 18, weight="bold")
    label(
        0.04,
        0.923,
        "26 новых задач   /   1 CPU-с обучения   /   64 и 128 меток   /   первые 6 разбиений",
        11,
    )
    label(0.04, 0.881, "←  Лучше PrefixPair", 10, blue, "bold")
    label(0.285, 0.881, "Лучше соперник  →", 10, red, "bold")
    label(0.96, 0.881, "Δ Log Loss × 1 000    ·    шкалы по столбцам", 10, ha="right")
    step = 0.0247
    first = 0.796
    positions = []
    for j, (panel, task) in enumerate(data.index):
        y = first - (j + int(j >= 12)) * step
        positions.append(y)
        label(0.04, y, task, 9)
    for y, v in ((first + 0.032, "12 задач"), (first - 12 * step, "14 задач")):
        label(0.04, y, v, 9, "#557084", "bold")
    for j, (rival, limit) in enumerate(
        zip(["Gate", "CatPath", "GateFull", "CatFull"], [10, 30, 10, 70], strict=True)
    ):
        left = 0.175 + 0.203 * j
        center = left + 0.088
        label(center, 0.830, rival, 11, weight="bold", ha="center")
        axis = fig.add_axes((left, 0.112, 0.176, 0.70))
        axis.set_ylim(0.112, 0.812)
        axis.set_xlim(-limit, limit)
        axis.axvline(0, color="#607788", lw=0.9)
        for i, (y, v) in enumerate(zip(positions, data[rival], strict=True)):
            assert abs(v) < limit
            if i % 2 == 0:
                axis.axhspan(y - 0.011, y + 0.011, color="#f2f6f7", zorder=-5)
            color = blue if v <= 0 else red
            axis.plot([0, v], [y, y], lw=2, color=color, solid_capstyle="round")
            axis.scatter([v], [y], s=17, c=color, zorder=5)
        for x in (-limit, 0, limit):
            label(
                center + x / limit * 0.081,
                0.100,
                str(x).replace("-", "−"),
                8,
                "#547082",
                ha="center",
            )
        axis.axis("off")
        avg = data[rival].mean()
        assert abs(avg - 1000 * table.loc[rival, "estimate"]) < 1e-10
        label(
            center,
            0.063,
            f"{avg:+.2f}".replace(".", ",").replace("-", "−"),
            11,
            blue if avg < 0 else red,
            "bold",
            "center",
        )
        label(center, 0.033, f"{int(table.loc[rival, 'wins'])} из 26", 9, ha="center")
    label(0.04, 0.063, "Среднее", 10, weight="bold")
    label(0.04, 0.033, "Победы", 9)
    out = BytesIO()
    fig.savefig(out, format="png", facecolor="white")
    return out.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    file = D / "transfer_plot.png"
    if p.parse_args().check:
        assert render() == file.read_bytes()
    else:
        file.write_bytes(render())
