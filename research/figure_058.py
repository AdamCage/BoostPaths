"""Rebuild Figure 1 of the conditional split study from the released tables."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("results/058")
INK, GRAY, L, Q = "#142f41", "#536978", "#006f79", "#bd471a"
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.edgecolor": "#b9c9cb",
        "text.color": INK,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "axes.labelcolor": INK,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.axisbelow": True,
        "ytick.major.size": 0,
        "xtick.major.size": 0,
    }
)


def read(name):
    with (ROOT / name).open(encoding="utf-8") as file:
        return [
            r
            for r in csv.DictReader(file)
            if (r["n"], r["r"], r["strength"]) == ("512", "32", "weak")
        ]


def plot():
    selection = read("selection.csv")
    risks = [r for r in read("risk.csv") if r["m"] == "16"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.2, 4.35), width_ratios=[1.06, 1])
    fig.subplots_adjust(left=0.075, bottom=0.18, right=0.967, top=0.76, wspace=0.31)
    for x, label in zip(
        (a, b), ("A   Chance that family A wins", "B   Change in expected log loss")
    ):
        x.set_title(label, loc="left", pad=38, fontsize=14, weight="bold")
    a.text(0, 1.083, "By number of splits in A", transform=a.transAxes, color=GRAY)
    b.text(
        0, 1.083, "16 splits in A, relative to independent noise", transform=b.transAxes, color=GRAY
    )
    a.grid(axis="y", color="#e2e8eb")
    a.set_ylim(0.45, 1.0)
    a.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1], ["50%", "60%", "70%", "80%", "90%", "100%"])
    coords = np.arange(len(selection))
    a.set_xticks(coords, [r["m"] for r in selection])
    a.set_xlim(-0.15, 4.55)
    a.set_xlabel("Family size", labelpad=7)
    a.axhline(0.5, color=GRAY, lw=1, ls=":")
    for key, label, color, marker, shift in (
        ("independent", "Independent", GRAY, "D", 0.0),
        ("quadratic_theory", "Quadratic", Q, "s", 0.009),
        ("shared_theory", "Linear", L, "o", -0.011),
    ):
        vals = [float(r[key]) for r in selection]
        a.plot(
            coords,
            vals,
            color=color,
            lw=2,
            ls="--" if key == "independent" else "-",
            marker=marker,
            ms=6,
            mfc="white",
            mew=1.6,
        )
        a.text(3.14, vals[-1] + shift, label, va="center", color=color, fontsize=10.4)
    b.grid(axis="x", color="#e2e8eb")
    b.set_xlim(-11.5, 11.5)
    b.set_xticks([-10, -5, 0, 5, 10])
    b.axvline(0, color=GRAY, lw=1)
    b.set_ylim(-0.5, 2.52)
    b.set_yticks([2, 1, 0], ["B", "A₁", "Null"])
    b.set_xlabel("Excess loss  ×  10⁵", labelpad=7)
    for mode, c, off in (("shared", L, 0.165), ("quadratic", Q, -0.165)):
        for y, target in zip((2, 1, 0), ("signal_B", "signal_A", "null")):
            val = next(
                float(r["excess"]) * 1e5
                for r in risks
                if r["mode"] == mode and r["target"] == target
            )
            b.barh(y + off, val, height=0.245, color=c)
            if val == 0:
                b.scatter([0], [y + off], s=22, color=c)
            b.text(
                val + (-0.28 if val < 0 else 0.50 if val == 0 else 0.28),
                y + off,
                f"{val:+.2f}".replace("-", "−") if val else "0",
                color=c,
                ha="right" if val < 0 else "left",
                va="center",
                fontsize=10.1,
            )
    fig.savefig(ROOT / "selection.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
