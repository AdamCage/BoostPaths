"""Plot evidence from audit.py and probe.py. Results shown in nats / observation."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
BLUE, TEAL, RED, INK = "#31577B", "#007669", "#AD472F", "#193048"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "font.size": 11,
    }
)


def base(title, subtitle):
    fig, ax = plt.subplots(figsize=(11.6, 5.75))
    fig.subplots_adjust(left=0.245, right=0.88, top=0.77, bottom=0.18)
    fig.text(0.028, 0.91, title, fontsize=18, fontweight="bold")
    fig.text(0.028, 0.845, subtitle, fontsize=11.4, color=BLUE)
    ax.spines[:].set_visible(False)
    ax.axvline(0, color=INK, lw=1.2)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#DEE7ED", lw=0.8)
    ax.tick_params(length=0, pad=7)
    ax.set_xlabel(
        "Разность Log Loss × 1 000    ·    слева лучше первый метод", labelpad=9
    )
    return fig, ax


def point(ax, i, row, level, color):
    v, l, r = [row[k] * 1000 for k in ("mean", "lo" + level, "hi" + level)]
    ax.errorbar(
        v, i, xerr=[[v - l], [r - v]], fmt="o", color=color, lw=2, capsize=4, ms=7
    )
    ax.text(
        1.035,
        i,
        f"{v:+.2f}".replace(".", ","),
        transform=ax.get_yaxis_transform(),
        va="center",
        ha="left",
        color=color,
        fontweight="bold",
    )


def plot_uci():
    fig, ax = base(
        "Насколько меняется потеря на 12 источниках UCI",
        "128 меток на обучение   ·   средние по 6 повторам внутри каждого источника",
    )
    df = (
        pd.read_csv(HERE / "contrasts.csv")
        .query("panel=='uci12' and subset=='all' and B=='128' and metric=='loss'")
        .set_index("pair")
    )
    pairs = [
        "Max-FB",
        "Max-CatCV",
        "Gate-FB",
        "Gate-CatCV",
        "Gate3-CatCV",
        "Scale3-Max3",
        "Gate-TabPFN",
    ]
    y = [7, 6, 4.6, 3.6, 2.6, 1.6, 0.6]
    for i, (pair, j) in enumerate(zip(pairs, y)):
        point(ax, j, df.loc[pair], "975" if i < 2 else "95", BLUE if i < 2 else TEAL)
    ax.axhline(5.3, color="#B6C5CE", lw=1)
    ax.set_yticks(
        y, [v.replace("-", " − ").replace("Autox3", "Auto ×3") for v in pairs]
    )
    ax.set_xlim(-24, 52)
    ax.set_ylim(0.05, 7.6)
    fig.text(
        0.033,
        0.035,
        "Синим — два первичных интервала 97,5%. Зелёным — разведочные интервалы 95%. TabPFN без дополнительной калибровки.",
        fontsize=10,
    )
    fig.savefig(HERE / "uci.png", dpi=155)
    plt.close(fig)


def plot_probe():
    fig, ax = base(
        "Полезна ли привязка веса к текущему дереву?",
        "Новые симуляции   ·   32 парные истории   ·   128 меток   ·   после калибровки   ·   интервалы 95%",
    )
    df = (
        pd.read_csv(HERE / "probe_summary.csv")
        .query("metric=='cal'")
        .set_index(["shape", "kind", "term"])
    )
    labels = ["Ступень", "XOR", "Линейный логит", "Логит со сменой знака"]
    for i, (s, k) in enumerate(
        [
            ("step", "main"),
            ("step", "interaction"),
            ("linear", "main"),
            ("linear", "interaction"),
        ]
    ):
        y = 3 - i
        point(ax, y + 0.15, df.loc[s, k, "max-local_vec"], "", TEAL)
        point(ax, y - 0.15, df.loc[s, k, "max-scale"], "", RED)
    for h in [0.5, 1.5, 2.5]:
        ax.axhline(h, color="#DEE7ED", lw=1)
    ax.set_yticks(range(4), labels[::-1])
    ax.set_ylim(-0.45, 3.45)
    ax.set_xlim(-26, 8)
    fig.text(
        0.035,
        0.035,
        "Max − перестановка вектора весов в окне из 16 деревьев",
        color=TEAL,
        fontweight="bold",
        fontsize=10.5,
    )
    fig.text(
        0.59,
        0.035,
        "Max − порог по дисперсии градиента",
        color=RED,
        fontweight="bold",
        fontsize=10.5,
    )
    fig.savefig(HERE / "probe.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    plot_uci()
    plot_probe()
