"""Rebuild two structural examples from retained split logs, without fitting."""

import argparse
import csv
import gzip
import re
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

from boostpaths.expression_paths.grammar import Expression, evaluate, tolerances

from .data import load

METHODS = (
    "local-4",
    "forced",
    "local-2",
    "local-3",
    "ratio-local",
    "scaled-fee",
    "shared-pool",
    "global-FE",
)
INK, GRAY, GRID = "#162d40", "#475e70", "#dce5eb"
LEFT, RIGHT, TRUE = "#7355aa", "#038779", "#dc5d22"


@dataclass(frozen=True)
class Node:
    id: int
    path: str
    expr: Expression
    cut: float
    mr: bool
    n: int

    @classmethod
    def read(cls, r):
        key = tuple(int(float(r[k])) for k in ("op", "a", "b", "c", "d"))
        return cls(
            int(r["node"]),
            r["path"],
            Expression.from_key(key),
            float(r["cut"]),
            bool(int(float(r["mr"]))),
            int(float(r["n"])),
        )

    def route(self, X, tol):
        v = evaluate(self.expr, X, tol)
        return np.where(np.isfinite(v), v > self.cut, self.mr)

    def describe(self):
        return (
            f"Узел {self.id} ({self.path or 'корень'}, обучение {self.n}) "
            f"`{self.expr} > {self.cut!r}`, неопределённые {'вправо' if self.mr else 'влево'}."
        )


@dataclass
class Example:
    source: Path
    name: str
    seed: int
    small: bool
    method: str
    attempt: int
    tree: int
    nodes: dict[str, Node]
    path: str

    def metadata(self):
        mode = {
            "forced": "forced, корень задан",
            "global-FE": "global-FE, словарь заморожен",
        }
        width = 5 if self.small and self.name == "segment" else 4 if self.small else 20
        return (
            f"{mode.get(self.method, self.method)}    ·    {width} "
            f"{'поля' if width == 4 else 'полей'}    ·    seed {self.seed}"
            f"    ·    попытка {self.attempt}    ·    дерево {self.tree}"
        )

    def data(self):
        """Check training counts and apply recorded rules on independent rows."""
        orig = load(self.name, self.seed, self.small)
        tol = tolerances(orig.train.X)

        def reach(X):
            mask = np.ones(len(X), dtype=bool)
            for i, side in enumerate(self.path):
                mask &= self.nodes[self.path[:i]].route(X, tol) == (side == "R")
            return X[mask]

        train = reach(orig.train.X)
        pivot = self.nodes[self.path]
        if len(train) != pivot.n:
            raise ValueError(f"{self.source} disagrees with training path {self.path}")
        if self.name == "segment":
            child = pivot.route(train, tol)
            if (
                np.sum(child) != self.nodes[self.path + "R"].n
                or np.sum(~child) != self.nodes[self.path + "L"].n
            ):
                raise ValueError("Sibling counts do not match routed training rows")
        shifted = None if orig.shift is None else reach(orig.shift.X)
        return orig, tol, reach(orig.test.X), shifted

    def describe(self):
        seq = [self.path[:i] for i in range(len(self.path) + 1)]
        if self.name == "segment":
            seq.extend([self.path + "L", self.path + "R"])
        rows = [f"[Журнал](nodes/{self.source.name}) · {self.metadata()}"]
        rows += [f"* {self.nodes[p].describe()}" for p in seq]
        return "\n\n".join(rows)


def select(base, name):
    """Select by structure and training size only. No test logits or labels."""
    winner, best = None, None
    pattern = re.compile(name + r"(-small)?-(\d+)\.csv\.gz$")
    for path in sorted((base / "nodes").glob(name + "-*.csv.gz")):
        m = pattern.fullmatch(path.name)
        if not m:
            continue
        small, seed = bool(m[1]), int(m[2])
        data = load(name, seed, small)
        truth = tuple(Expression(*item) for item in data.truth)
        with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as f:

            def key(row):
                return row["method"], int(row["attempt"]), int(row["tree"])

            for (method, attempt, tree), lines in groupby(csv.DictReader(f), key):
                if method not in METHODS:
                    continue
                nodes = {r["path"]: Node.read(r) for r in lines}
                for p, parent in nodes.items():
                    if name == "ros":
                        if parent.expr != truth[0]:
                            continue
                        tier = (METHODS.index(method), int(bool(p)))
                    else:
                        l, r = nodes.get(p + "L"), nodes.get(p + "R")
                        if (
                            not l
                            or not r
                            or "axis" in (l.expr.op, r.expr.op)
                            or l.expr == r.expr
                        ):
                            continue
                        split_s = (
                            parent.expr == Expression("axis", (data.segment,))
                            and 0 <= parent.cut < 1
                        )
                        exact = (l.expr, r.expr) == truth
                        tier = (
                            0
                            if split_s and exact
                            else 1
                            if exact
                            else 2
                            if split_s
                            else 3
                        )
                        tier = (tier, int(l.expr.op == r.expr.op))
                    score = (
                        tier,
                        small,
                        METHODS.index(method),
                        attempt,
                        len(p),
                        -parent.n,
                        seed,
                        tree,
                        parent.id,
                    )
                    if best is None or score < best:
                        best = score
                        winner = Example(
                            path, name, seed, small, method, attempt, tree, nodes, p
                        )
    if winner is None:
        raise ValueError(f"No recorded {name} example. Do not draw a fictitious split.")
    return winner


def decimal(x, precision=4):
    return f"{x:.{precision}g}".replace(".", ",").replace("-", "−")


def layout(ex, title, *, siblings=False):
    fig = plt.figure(figsize=(12, 7.3 if siblings else 6.4), facecolor="white")
    fig.text(0.063, 0.91, title, fontsize=22, weight="bold", color=INK)
    fig.text(0.065, 0.855, ex.metadata(), fontsize=12, color=GRAY)
    axs = [
        fig.add_axes((x, 0.205, 0.395, 0.433 if siblings else 0.497))
        for x in (0.094, 0.579)
    ]
    for ax in axs:
        ax.set_axisbelow(True)
        ax.grid(color=GRID, lw=0.7)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=10, colors=GRAY)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
            axis.set_major_formatter(FuncFormatter(lambda x, _: decimal(x)))
    return fig, axs


def finish(fig, filename, both=True):
    handles = [
        Line2D([], [], linestyle="", marker="o", color=color, markersize=7, label=name)
        for color, name in [(LEFT, "Влево"), (RIGHT, "Вправо")]
    ]
    if both:
        handles += [
            Line2D([], [], color=INK, lw=2, label="Порог дерева"),
            Line2D([], [], color=TRUE, lw=2, ls=(0, (3, 3)), label="Порог генератора"),
        ]
    fig.legend(
        handles=handles,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        ncol=len(handles),
        fontsize=11,
        labelcolor=INK,
        handletextpad=0.7,
        columnspacing=2,
    )
    fig.savefig(filename, dpi=175, metadata={"Software": "BoostPaths 254"})
    plt.close(fig)


def points(ax, x, y, side, limits):
    # Histograms never export synthetic rows. Marker area tracks binned counts.
    for right, color in [(False, LEFT), (True, RIGHT)]:
        keep = side == right
        count, xx, yy = np.histogram2d(x[keep], y[keep], bins=(128, 104), range=limits)
        i, j = np.nonzero(count)
        ax.scatter(
            (xx[i] + xx[i + 1]) / 2,
            (yy[j] + yy[j + 1]) / 2,
            s=9 * np.sqrt(count[i, j]),
            color=color,
            lw=0,
            alpha=0.68,
        )
    ax.set_xlim(*limits[0])
    ax.set_ylim(*limits[1])


def plane(ax, node, X, tol, truth, scale=1):
    a, b = node.expr.indices
    side = node.route(X, tol)
    if node.expr.op == "ratio":
        points(ax, X[:, b] / scale, X[:, a] / scale, side, ((-1, 56), (-17, 39)))
        unit = "" if scale == 1 else " / 10⁴"
        ax.set_xlabel("Выручка R" + unit, labelpad=9)
        ax.set_ylabel("Прибыль P" + unit, labelpad=9)
        x = np.array([0.0, 56.0])
        ax.set_xticks(np.arange(0, 51, 10))
        ax.set_yticks(np.arange(-10, 31, 10))

        def paths(t):
            return [(x, x * t)]
    else:
        bound = max(3.0, np.ceil(np.max(np.abs(X[:, (a, b)]))) if len(X) else 3.0)
        points(ax, X[:, a], X[:, b], side, ((-bound, bound),) * 2)
        ax.set_xlabel(f"Поле x[{a}]", labelpad=9)
        ax.set_ylabel(f"Поле x[{b}]", labelpad=9)

        def paths(t):
            if t == 0:
                x = np.array([-bound, bound])
                return [(x, 0 * x), (0 * x, x)]
            x = np.geomspace(abs(t) / bound, bound, 500)
            return [(x, t / x), (-x, -t / x)]

    for value, color, style in ((node.cut, INK, "-"), (truth, TRUE, (0, (3, 3)))):
        for xx, yy in paths(value):
            ax.plot(xx, yy, lw=2, ls=style, color=color)


def ros(ex, output):
    ds, tol, normal, shifted = ex.data()
    node = ex.nodes[ex.path]
    fig, axs = layout(ex, "Разрез по марже при смене масштаба выручки")
    for ax, X, scale, label in zip(
        axs,
        (normal, shifted),
        (1, 1e4),
        ("Исходный диапазон", "Выручка увеличена в 10 000 раз"),
    ):
        plane(ax, node, X, tol, ds.thresholds[0], scale)
        ax.set_title(label, loc="left", fontsize=13, weight="bold", pad=12)
    text = (
        f"Узел {node.id}     ·     P / R > {decimal(node.cut, 6)}"
        f"     ·     истинный порог {decimal(ds.thresholds[0])}"
    )
    fig.text(0.065, 0.778, text, fontsize=12, color=INK)
    finish(fig, output / "ros.png")
    p, r = node.expr.indices
    return (
        f"## Рентабельность\n\n![Разрез по марже](ros.png)\n\n{ex.describe()}\n\n"
        f"Прибыль P равна `x[{p}]`, выручка R равна `x[{r}]`. На этих строках R положительна. "
        f"Сплошная линия задаёт P = {node.cut!r} × R, пунктирная соответствует марже "
        f"{ds.thresholds[0]}. Справа обе оси поделены на 10 000. "
        f"Это две независимые выборки с одинаковым законом маржи. "
        f"Число объектов в узле слева {len(normal)}, справа {len(shifted)}. "
        "График показывает действие одного разреза. Остальные части ансамбля могут "
        "зависеть от абсолютного масштаба выручки."
    )


def distribution(ax, node, X, tol):
    values = evaluate(node.expr, X, tol)
    right = node.route(X, tol)
    finite = np.isfinite(values)
    a, b = np.quantile(values[finite], [0.01, 0.99]) if np.any(finite) else (0.0, 1.0)
    a, b = min(a, node.cut), max(b, node.cut)
    if a == b:
        a, b = a - 0.5, b + 0.5
    edges = np.unique(np.append(np.linspace(a, b, 26), node.cut))
    ax.hist(
        [np.clip(values[finite & (right == i)], a, b) for i in [0, 1]],
        bins=edges,
        color=[LEFT, RIGHT],
        stacked=True,
        rwidth=0.94,
    )
    ax.axvline(node.cut, lw=2, color=INK)
    ax.set_xlabel("Значение формулы", labelpad=9)
    ax.set_ylabel("Число объектов", labelpad=9)


def siblings(ex, output):
    ds, tol, X, _ = ex.data()
    parent = ex.nodes[ex.path]
    left, right = (ex.nodes[ex.path + c] for c in "LR")
    match = (left.expr, right.expr) == tuple(Expression(*item) for item in ds.truth)
    segment = parent.expr == Expression("axis", (ds.segment,)) and 0 <= parent.cut < 1
    exact = match and segment
    title = "Два разреза в соседних узлах одного дерева"
    fig, axs = layout(ex, title, siblings=True)
    label = "Сегмент S > 0" if segment else f"{parent.expr} > {decimal(parent.cut)}"
    fig.text(
        0.5,
        0.782,
        f"Узел {parent.id}    ·    {label}",
        fontsize=13,
        color=INK,
        ha="center",
        weight="bold",
    )
    sides = parent.route(X, tol)
    for k, (ax, node) in enumerate(zip(axs, (left, right))):
        x = 0.2915 + 0.485 * k
        fig.add_artist(
            Line2D(
                [0.5, 0.5, x, x],
                [0.77, 0.757, 0.757, 0.739],
                lw=1.2,
                color=GRAY,
                transform=fig.transFigure,
            )
        )
        label = f"S = {k}" if segment else ("Левая ветвь", "Правая ветвь")[k]
        fig.text(
            x,
            0.708,
            f"{label}    ·    узел {node.id}    ·    n = {node.n}",
            ha="center",
            fontsize=11,
            color=GRAY,
        )
        part = X[sides == k]
        if exact:
            plane(ax, node, part, tol, ds.thresholds[k])
        else:
            distribution(ax, node, part, tol)
        formula = "P / R" if k == 0 and exact else str(node.expr).replace("*", " × ")
        ax.set_title(
            f"{formula} > {decimal(node.cut, 6)}", pad=10, fontsize=14, weight="bold"
        )
    finish(fig, output / "siblings.png", both=exact)
    if exact:
        line = (
            f"Обе формулы используют поля генератора при S = `x[{ds.segment}]`. "
            f"Истинные пороги равны {ds.thresholds[0]} и {ds.thresholds[1]}. "
            "Совпадение полей и операций допускает расхождение порогов."
        )
    else:
        line = (
            "Показаны распределения фактических формул в двух потомках. "
            "Верная последовательность сегмент, отношение, произведение здесь не восстановлена. "
            "Крайние 1 % конечных значений с каждой стороны включены в крайние столбцы, "
            "диапазон расширен до порога. Чёрная черта показывает порог узла."
        )
    return (
        f"## Соседние разрезы\n\n![Два соседних узла](siblings.png)\n\n{ex.describe()}\n\n"
        f"{line} В заголовках n относится к обучению. После разреза в родителе "
        f"число тестовых объектов слева равно {np.sum(~sides)}, справа {np.sum(sides)}. "
        "Цвет показывает решение уже в соответствующем дочернем узле."
    )


def build(base, output):
    output.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.labelsize": 11,
        }
    )
    sections = [
        "# 254. Два примера из журналов разрезов",
        (
            "Примеры выбраны после обучения по структуре сохранённых деревьев без сравнения "
            "тестовых потерь. Для ROS ищем отношение правильных полей, выбирая сначала режим "
            "и отдавая приоритет корню в пределах режима. "
            "Для соседей предпочтительна развилка по сегменту с верными формулами обеих ветвей. "
            "При прочих равных предпочтение отдаётся широкой задаче, затем режимам "
            "`local-4`, `forced`, `local-2` и далее по порядку в "
            "[коде](../../research/expression254/figures.py). В `forced` корень по сегменту задан. "
            "Частоту таких находок по иллюстрациям оценить нельзя."
        ),
        (
            "Номера попыток, деревьев, узлов и столбцов начинаются с нуля. "
            "На рисунках задействованы только синтетические входы из соответствующего тестового "
            "разбиения и отдельной выборки переноса. Ответы при отборе и визуализации не нужны. "
            "Круги обозначают занятые ячейки сетки 128 × 104 по каждой ветви. Площадь круга "
            "пропорциональна квадратному корню из числа объектов в ячейке. Цвет кодирует ветвь "
            "по значениям до группировки, на границе центры ячеек могут пересечь линию. "
            "Истинный и найденный пороги могут почти совпадать."
        ),
        ros(select(base, "ros"), output),
        siblings(select(base, "segment"), output),
    ]
    (output / "figures.md").write_bytes(("\n\n".join(sections) + "\n").encode("utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("results/254"))
    args = parser.parse_args()
    build(args.base, args.base)
