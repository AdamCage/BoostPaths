"""Descriptive ROC-AUC decomposition, supplementary to the 041 Log Loss protocol."""
import argparse
import csv
import io
from pathlib import Path

import numpy as np

from .temporal_real_figure import DEFAULT, GRID, INK, MUTED, PROFILES, SOURCES, _axes, _number


PERIODS = ("train", "validation", "test", "holdout")
NAMES = ("Свободный", "Глубина до 4", "Консервативный")


def _read(folder, stem, source, field, method, count):
    with (folder / f"{stem}.csv").open(encoding="utf-8", newline="") as stream:
        items = [r for r in csv.DictReader(stream)
                 if r["source"] == source and r["horizon"] == "far" and r[field] == method]
    items.sort(key=lambda r: int(r["window"]))
    if [int(r["window"]) for r in items] != list(range(count)):
        raise ValueError(f"Incorrect windows for {source}/{method}")
    scores = np.array([[float(r[p + "_auc"]) for p in PERIODS] for r in items])
    if not np.isfinite(scores).all():
        raise ValueError(f"Undefined ROC-AUC for {source}/{method}")
    return scores


def summarize(folder):
    """Average within-window deviations. Contrasts are signed differences of AUCs."""
    for source, count in zip(SOURCES, (14, 2), strict=True):
        for method in [m for m, _, _ in PROFILES] + ["C"]:
            contrast = method == "C"
            stem, field = ("contrasts", "contrast") if contrast else ("windows", "method")
            a = _read(folder, stem, source, field, method, count)
            gap = a[:, 0] - a[:, 3]
            yield {"source": source, "method": method, "windows": count,
                   **dict(zip(PERIODS, a.mean(axis=0), strict=True)),
                   "train_minus_holdout": gap.mean(), "positive_gap": int((gap > 0).sum()),
                   "spread": None if contrast else a.std(axis=1).mean(),
                   "absolute": None if contrast else np.abs(a[:, 2] - a[:, 3]).mean()}


def table(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f"{v:.12f}" if isinstance(v, np.floating) else v
                         for k, v in row.items()})
    return buf.getvalue().encode("utf-8")


def plot(rows, path):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(13.6, 6.7), facecolor="white")
    fig.text(.04, .914, "Где сокращается разрыв между обучением и холдаутом",
             fontsize=20, weight="bold", color=INK)
    fig.text(.04, .85, "Средняя ROC-AUC по окнам. В каждом окне выбрана одна модель "
             "на профиль по минимуму Log Loss на валидации.", fontsize=11, color=MUTED)
    for x, source, title in zip((.083, .568), SOURCES,
                                ("SBA 7(a)   ·   14 окон", "Prosper   ·   2 окна"), strict=True):
        fig.text(x, .765, title, size=14, weight="bold", color=INK)
        ax = _axes(fig, x, .352, .36, 2)
        ax.set(xlim=(-.28, 3.28), ylim=(.63, .835), yticks=np.arange(.65, .84, .04),
               xticks=range(4), xticklabels=("Train", "Validation", "Test", "Дальний H"))
        ax.axvspan(2.5, 3.28, color="#F1F6F9", lw=0., zorder=0)
        data = {r["method"]: r for r in rows if r["source"] == source}
        for j, (m, color, marker) in enumerate(PROFILES):
            ax.plot(np.arange(4) + (j-1)*.063, [data[m][p] for p in PERIODS], lw=2.2,
                    color=color, marker=marker, ms=7.6, markeredgecolor="white",
                    markeredgewidth=.9, label=NAMES[j])
        for j, (label, key) in enumerate([("Train", "train"), ("Дальний H", "holdout"),
                                          ("Разрыв", "train_minus_holdout")]):
            left = x + j*.137
            change = data["conservative"][key] - data["free"][key]
            fig.text(left, .213, label, size=11, color=MUTED)
            fig.text(left, .155, _number(change, 5, True), weight="bold", size=14, color=INK)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, .012),
               ncol=3, frameon=False, handlelength=2, labelcolor="linecolor",
               prop=dict(size=11, weight="bold"))
    fig.text(.04, .264, "Изменения при переходе от свободного профиля к консервативному. "
             "Разрыв равен AUC на Train минус AUC на дальнем H.", color=MUTED, size=10.6)
    fig.savefig(path, dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=DEFAULT)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    rows = list(summarize(args.out))
    file = args.out / "ranking.csv"
    if args.check:
        if file.read_bytes() != table(rows):
            raise ValueError("Ranking table differs")
    else:
        file.write_bytes(table(rows))
        plot(rows, args.out / "ranking.png")
