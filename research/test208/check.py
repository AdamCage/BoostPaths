"""Rebuild study 208 from its journal and the frozen 200 controls using Python -BS."""
from itertools import product
from math import sqrt
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.confirm143.check_bench import LIBS, _csv, _rank
from research.confirm143.check_scale import _protocol
from research.joint115.verify import archive, close, require, table
from research.ratio188.verify import validate
from research.subtree177.verify import contrast, pooled
from research.suite169.check import _hashes, _pair


MODELS = ("hybrid", "aligned", "shared", *LIBS)
SEEDS = {"field": (182011, 182014), "small": (143011, 143014), "wide": (194011, 194014)}
FIELDS = ("logloss", "auc", "brier", "cpu", "fraction90", "top3", "mask_win")
FIXED = (0, 2, 3, 4)


def _panels():
    cfg, old, growth = _protocol(208), _protocol(200), _protocol(207)
    paths = {f"src/boostpaths/grown_routes/{m}.py" for m in ("__init__", "model", "search")}
    require(set(cfg["files"]) == paths | {"research/test208/plan.md", "research/test208/run.py",
            "results/200/protocol.json", "results/200/runs.jsonl", "results/200/tasks.csv",
            "results/207/protocol.json"} and
            all(cfg["files"][p] == growth["files"][p] for p in paths), "208 registered files")
    require(tuple(cfg["models"]) == MODELS and tuple(old["models"]) == MODELS[1:]
            and growth["models"][0] == "hybrid", "208 methods")
    panels = dict(**_protocol(192)["order"], wide=_protocol(194)["order"])
    require(panels == old["order"] == cfg["order"] and
            {k: len(v) for k, v in panels.items()} == {"field": 25, "small": 34, "wide": 24}
            and len(set().union(*panels.values())) == 83, "208 panels")
    return panels


def _fit(row, key):
    validate(row, key)
    _hashes(row, "data_hash split_hash design_hash groups_hash training_hash curves_hash pred_hash", key)
    require(row["eligible"] and row["n"] == 32 and 4 <= row["groups"] <= row["features"]
            and row["n_train"] == row["n_inner"] + row["n_valid"]
            and 0 < row["n_valid"] < row["retained"] <= row["n_train"]
            and all(0 <= v < float("inf") for v in (row["cpu"], row["predict"], row["shift"],
                                                     row["explain"]["seconds"], *row["path_losses"])),
            (key, "208 sizes and fit"))
    close(row["cutoff"], .65 * min(1., sqrt(1500. / row["retained"])))
    close(sum(row["weights"]), 1.)
    paths = row["structure"]["paths"]
    require(len(paths) == len(row["rounds"]) == len(row["aligned"]) == 6 and
            all(type(n) is type(k) is type(c) is int and n == p["trees"]
                and 0 <= c <= (0 if i in FIXED else (n+3)//4)
                for i, (n, k, c, p) in enumerate(zip(row["rounds"], row["evaluated"],
                                                      row["aligned"], paths, strict=True))),
            (key, "208 horizons or modified grids"))
    for field in row["structure"].keys() - {"paths"}:
        close(row["structure"][field], sum(w * p[field] / p["trees"]
                                           for w, p in zip(row["weights"], paths, strict=True)))


def _points(panels, old, new):
    panel = {t: p for p, tasks in panels.items() for t in tasks}
    expected = {(t, s) for t, p in panel.items() for s in SEEDS[p]}
    rows = {}
    for ref, r in zip(old, new, strict=True):
        key = ref["task"], ref["seed"]
        require(key in expected and key not in rows, (key, "208 duplicate or unknown job"))
        _fit(ref, (*key, "aligned"))
        _fit(r, (*key, "hybrid"))
        design = ("data_hash", "split_hash", "groups_hash", "training_hash", "design_hash", "slack",
                  "n_train", "n_test", "n_inner", "n_valid", "retained", "groups", "features")
        require(all(r[k] == ref[k] for k in design) and r.get("outer") == ref.get("outer")
                and all(r["attribution"]["oracle"][k]["changed"] ==
                        ref["attribution"]["oracle"][k]["changed"] for k in ("groups", "columns")),
                (key, "208 unpaired design"))
        require(all(r[k][i] == ref[k][i] for k in ("path_losses", "evaluated", "rounds", "gates")
                    for i in FIXED) and all(r["structure"]["paths"][i] == ref["structure"]["paths"][i]
                                            for i in FIXED), (key, "208 altered control path"))
        rows[key] = {"aligned": ref, "hybrid": r}
    require(rows.keys() == expected, "208 missing jobs")

    # Ranking uses the published precision of all five controls, including aligned.
    points = {}
    for v in table(200, "tasks", 415):
        t, m = v["task"], v["model"]
        require(v["panel"] == panel[t] and bool(v["modified"]) == (m == "aligned"),
                (t, m, "200 control"))
        points[t, m] = dict(task=t, model=m, panel=panel[t],
                            modified=float(v["modified"]) if v["modified"] else None,
                            **{k: float(v[k]) for k in FIELDS})
    require(points.keys() == set(product(panel, MODELS[1:])), "208 incomplete control table")
    for t, p in panel.items():
        for m in ("aligned", "hybrid"):
            a, b = [rows[t, s][m] for s in SEEDS[p]]
            require(all(a[k] == b[k] for k in ("design_hash", "data_hash", "groups_hash")),
                    (t, m, "208 changed evaluation sample"))
            paired = _pair(a, b)
            metrics = {k: paired[k] for k in FIELDS}
            metrics["modified"] = mean(sum(r["aligned"]) for r in (a, b))
            if m == "aligned":
                for k, value in metrics.items():
                    close(points[t, m][k], value)
            else:
                points[t, m] = dict(task=t, model=m, panel=p, **metrics)
    _rank(points, panel, MODELS)
    return points


def check208():
    panels = _panels()
    points = _points(panels, archive(200, 166), archive(208, 166))
    _csv(208, "tasks", "task model", list(points.values()))
    means, effects = [], []
    pairs = [("hybrid", m) for m in MODELS[1:]]
    for p, tasks in dict(**panels, all=sum(panels.values(), [])).items():
        means.extend(pooled([points[t, m] for t in tasks], model=m, panel=p) for m in MODELS)
        effects.extend(contrast(points, tasks, pairs, p))
    _csv(208, "means", "panel model", means)
    _csv(208, "effects", "panel model metric rival", effects)
    print("208 verified 166 fits on 83 known sources, 498 points, 24 means and 80 contrasts.")


if __name__ == "__main__":
    check208()
