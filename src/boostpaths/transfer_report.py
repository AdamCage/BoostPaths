"""Descriptive cross-checks, one reproducible explanation and two figures."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
from scipy.special import expit

from . import cycle2, engines, shift
from .cli import dump, sha

PUBLIC = Path("results/005")
CREDIT = Path("results/006")
ALG = {"catboost": "CatBoost", "xgboost": "XGBoost", "lightgbm": "LightGBM"}
INK, TEAL, RED, MUTED, GRID = "#162c45", "#007972", "#b73922", "#465f78", "#dce4ec"


def diagnostics(rows, amounts):
    """Count declines hidden by positive endpoints. Return a lower-median example."""
    selected = [r for r in rows if int(r["n_high"]) == 9]
    result = {}
    example = None
    for name in ("all", *ALG):
        subset = [r for r in selected if name == "all" or r["algorithm"] == name]
        probs = np.array([[float(r[f"q{a}"]) for a in amounts] for r in subset])
        drops = -np.diff(probs, axis=1).min(axis=1)
        rising = probs[:, -1] - probs[:, 0] > 1e-12
        cases = np.flatnonzero(rising & (drops > 1e-12))
        if name == "all":
            order = sorted(cases, key=lambda i: (drops[i], subset[i]["algorithm"],
                                                   int(subset[i]["replicate"]), int(subset[i]["row"])))
            example = subset[order[(len(order)-1)//2]]
        result[name] = dict(pairs=len(subset), rising=int(rising.sum()), hidden=len(cases),
                            hidden_median=float(np.median(drops[cases])),
                            hidden_q90=float(np.quantile(drops[cases], .9)),
                            hidden_gt_1pp=int(np.sum(drops[cases] > .01)),
                            hidden_gt_2pp=int(np.sum(drops[cases] > .02)),
                            any_drop=int(np.sum(drops > 1e-12)),
                            any_gt_1pp=int(np.sum(drops > .01)))
    overlap, slots = 0, 0
    for key in sorted({(r["algorithm"], r["replicate"]) for r in selected}):
        batch = [r for r in selected if (r["algorithm"], r["replicate"]) == key]
        k = len(batch) // 10
        unstable, error = (set(np.argsort([-float(r[col]) for r in batch], kind="stable")[:k])
                           for col in ("instability", "error"))
        overlap += len(unstable & error)
        slots += k
    result["top_decile_overlap"] = {"overlap": overlap, "slots": slots}
    return result, example


def _fork(tree, pair):
    """First diverging split of a numeric LightGBM tree."""
    node = tree["tree_structure"]
    while "split_feature" in node:
        col = node["split_feature"]
        if node["decision_type"] != "<=":
            raise ValueError("Non-numeric split")
        flag = pair[:, col] <= node["threshold"]
        if flag[0] != flag[1]:
            return dict(feature=col, threshold=node["threshold"], values=pair[:, col].tolist())
        node = node["left_child" if flag[0] else "right_child"]
    raise ValueError("Identical leaves")


def explain(cfg, row):
    key = row["algorithm"], int(row["replicate"]), int(row["n_high"])
    idx = int(row["row"])
    train, query, grid, seed, *_ = shift._inputs(cfg, key)
    model = engines.fit(key[0], train.X, train.y, seed, iterations=cfg["iterations"])
    X = np.vstack([s.X[idx] for s in grid])
    path = engines.prediction_path(key[0], model, X)
    raw = engines.margin(key[0], model, X)
    q = expit(raw)
    p = np.array([s.p[idx] for s in grid])
    for estimates, field in ((q, "q"), (p, "p")):
        np.testing.assert_allclose(estimates, [float(row[f"{field}{a}"]) for a in cfg["amounts"]],
                                   rtol=0, atol=1e-12)
    start = int(np.argmin(np.diff(q)))
    after = start + 1
    changes = path.increments[after] - path.increments[start]
    np.testing.assert_allclose(changes.sum(), raw[after]-raw[start], atol=1e-12, rtol=0)
    if key[0] != "lightgbm":
        raise ValueError("Different illustration, recheck tree-split extraction")
    trees = model.dump_model()["tree_info"]
    train_id = engines._leaf(key[0], model, train.X)
    details = []
    for t in np.flatnonzero(changes):
        branch = _fork(trees[t], X[start:after+1])
        ids = path.leaf[start:after+1, t]
        match = train_id[:, t, None] == ids
        details.append(dict(tree=int(t)+1, difference=float(changes[t]), fork=branch,
                            leaf_ids=ids.tolist(), increments=path.increments[start:after+1, t].tolist(),
                            training_rows=match.sum(axis=0).tolist(),
                            high_training_rows=match[train.amount > 25].sum(axis=0).tolist()))
    return dict(algorithm=key[0], replicate=key[1], n_high=key[2], row=idx,
                revenue=float(query.revenue[idx]), debt=float(query.debt[idx]),
                amounts=cfg["amounts"], p=p.tolist(), q=q.tolist(), step=start,
                changes=details, cumulative=np.cumsum(changes).tolist())


def _style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelcolor=MUTED, pad=6, labelsize=10)
    ax.set_axisbelow(True)


def num(x, n=2):
    return f"{x:.{n}f}".replace(".", ",").replace("-", "−")


def plot_case(c, out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.2, 4.9), gridspec_kw={"wspace": .25})
    fig.subplots_adjust(left=.07, right=.97, top=.73, bottom=.22)
    fig.text(.028, .91, "Как рост суммы приводит к локальному снижению прогноза",
             color=INK, fontsize=18, weight="bold")
    fig.text(.03, .835, "LightGBM   /   9 повышенных заявок из 3 000   /   одна синтетическая компания",
             color=MUTED, fontsize=11)
    for ax in (a, b):
        _style(ax)
        ax.grid(axis="y", color=GRID)
    x = c["amounts"]
    step = c["step"]
    pair = slice(step, step+2)
    a.set_title("Вероятность дефолта, %", loc="left", fontsize=12, color=INK, pad=10)
    a.axvspan(x[step], x[step+1], color="#fcf0ea")
    for key, color, label in (("q", INK, "Модель"), ("p", TEAL, "Генератор")):
        a.plot(x, np.array(c[key])*100, marker="o", color=color, lw=2.3, label=label, ms=5)
    a.plot(x[pair], np.array(c["q"])[pair]*100, color=RED, marker="o", lw=3, ms=6)
    a.set_xticks(x)
    a.set_ylim(3.55, 8.6)
    a.set_xlabel("Запрошенная сумма, млн", color=MUTED, labelpad=8)
    a.legend(loc="center left", bbox_to_anchor=(0, .36), frameon=False, ncol=2, fontsize=10)
    b.set_title(f"Разность логитов при {x[step+1]} и {x[step]} млн",
                loc="left", fontsize=12, color=INK, pad=10)
    y = np.r_[0., c["cumulative"]]
    b.axhline(0, color=MUTED, lw=.9)
    b.step(np.arange(len(y)), y, color=INK, lw=2.3, where="post")
    for event in c["changes"]:
        t = event["tree"]
        b.plot([t, t], [y[t-1], y[t]], color=TEAL if event["difference"] > 0 else RED, lw=3)
    t = min(c["changes"], key=lambda d: d["difference"])["tree"]
    b.annotate(f"Дерево {t}", xy=(t, (y[t-1]+y[t])/2), xytext=(45, -.041), fontsize=10,
               color=RED, arrowprops={"arrowstyle": "->", "color": RED})
    b.set_xlabel("Число деревьев в модели", color=MUTED, labelpad=8)
    b.set_ylim(-.092, .04)
    b.set_xlim(0, 101)
    b.set_yticks([-.08, -.04, 0, .04])
    b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: num(v)))
    fig.text(.03, .045, "Среди случаев со скрытым снижением выбран пример с медианной величиной падения. "
             "По вертикали справа показан накопленный эффект.", color=MUTED, fontsize=9.4)
    fig.savefig(out, dpi=155)
    plt.close(fig)


def plot_transfer(s, out):
    records = [("Все группы", s), ("Обучение на 300 строках", s["by_n_train"]["300"]),
               ("Обучение на 700 строках", s["by_n_train"]["700"])]
    records.extend((label, s["by_algorithm"][k]) for k, label in ALG.items())
    records.extend((label, s["by_dataset"][k]) for k, label in
                   (("german", "South German Credit"), ("banknote", "Banknote Authentication"),
                    ("wine", "Wine Quality"), ("bank", "Bank Marketing")))
    fig, ax = plt.subplots(figsize=(11.6, 6.2))
    fig.subplots_adjust(left=.26, right=.96, bottom=.14, top=.79)
    _style(ax)
    fig.text(.035, .915, "Как сведения о листьях меняют полноту отбора",
             color=INK, weight="bold", fontsize=18)
    fig.text(.036, .854, "Доля найденных нестабильных прогнозов при проверке 25 из 250 объектов, %",
             color=MUTED, fontsize=11)
    ax.grid(axis="x", color=GRID)
    ys = [0, 1.5, 2.5, 4, 5, 6, 7.5, 8.5, 9.5, 10.5]
    for y, (_, row) in zip(ys, records, strict=True):
        a, b = [row["recall"][k]*100 for k in ("base", "support")]
        ax.plot([a, b], [y, y], color="#a6c5cc", lw=3)
        for value, d, color, align in ((a, -.63, MUTED, "right"), (b, .63, TEAL, "left")):
            ax.scatter(value, y, color=color, s=44, zorder=3)
            ax.text(value+d, y, num(value), ha=align, va="center", color=color, fontsize=10.4)
        ax.text(52.5, y, "+"+num(b-a), ha="right", va="center", fontsize=10.4, weight="bold", color=TEAL)
    ax.set_yticks(ys, [label for label, _ in records])
    ax.get_yticklabels()[0].set_weight("bold")
    ax.set_xlim(22, 53)
    ax.set_ylim(11.25, -1.05)
    ax.set_xticks([25, 30, 35, 40, 45])
    ax.text(52.5, -.85, "Δ, п.п.", ha="right", va="center", color=INK, fontsize=10)
    fig.text(.037, .048, "●  Балл, расстояния, SHAP и статистики вкладов", fontsize=10.5, color=MUTED)
    fig.text(.49, .048, "●  Тот же набор с информацией о листьях", fontsize=10.5, color=TEAL)
    fig.savefig(out, dpi=155)
    plt.close(fig)


def main():
    report = cycle2.verify("005", PUBLIC)
    credit = cycle2.verify("006", CREDIT)
    cfg = json.loads(Path("experiments/006.json").read_text(encoding="utf-8"))
    with (CREDIT / "shift_rows.csv").open(newline="", encoding="utf-8") as file:
        summary, row = diagnostics(list(csv.DictReader(file)), cfg["amounts"])
    case = explain(cfg, row)
    dump(CREDIT / "hidden-drops.json", dict(status="post_hoc", source=credit["scores_sha256"],
         code=sha(Path(__file__)), summary=summary, case=case))
    plot_case(case, CREDIT / "case.png")
    plot_transfer(report["outcome"], PUBLIC / "transfer.png")


if __name__ == "__main__":
    main()
