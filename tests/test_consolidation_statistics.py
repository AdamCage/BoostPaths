"""Synthetic-only checks of the locked family analysis for study 266."""
import csv
import json
import math
from itertools import combinations
from statistics import NormalDist

import numpy as np
import pytest

from research.consolidation import statistics as stats


def row(method="c", task="x", fold=0, **kwargs):
    record = dict(method=method, task=task, fold=fold, family=task, mode="budget",
                  status="ok", p=10, temporal=False, grouped=False, categorical=False,
                  loss=0.5, cpu=2., wall=2.1, p95=1., rss=100., auc=.7, ap=.75,
                  brier=.25, ece=.05, tail=.1)
    return {**record, **kwargs}


def read(root, name):
    with (root / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def only(records, **criteria):
    matched = [r for r in records if all(r[k] == v for k, v in criteria.items())]
    assert len(matched) == 1
    return matched[0]


def panel():
    # A and B share a family. A has three folds, B has only one.
    rows = []
    for task, family, p, losses, latency in (
        ("A", "ab", 10, [.40, .52, .43], 0.6),
        ("B", "ab", 50, [.47], 0.8),
        ("C", "c", 100, [.55], 0.5),
        ("D", "d", 500, [.49], 0.9),
        ("E", "e", 501, [.50], 0.6),
    ):
        for fold, loss in enumerate(losses):
            flags = dict(family=family, p=p, grouped=task == "B", temporal=task == "C",
                         categorical=task in ("B", "C"))
            rows.extend([row("c", task, fold, **flags),
                         row("u", task, fold, loss=loss, p95=latency, **flags)])
    return rows


def test_independent_family_replay(tmp_path):
    pairs = stats.summarize(list(reversed(panel())), "S", tmp_path)
    assert len(pairs) == 2
    r = only(pairs, candidate="u", reference="c")
    # Independent fold, task and family calculations.
    d = np.array([-.04, .05, -.01, 0.])
    ratio = np.array([.7, .5, .9, .6])
    assert (r["tasks"], r["families"]) == (5, 4)
    assert r["mean"] == pytest.approx(sum(d)/4)
    assert r["median"] == pytest.approx(-.005)
    assert r["mean_task"] == pytest.approx((-.05-.03+.05-.01)/5)
    assert r["sd"] == pytest.approx(np.sqrt(sum(d*d)/3))
    assert r["p95_ratio"] == pytest.approx(.675)
    assert r["worst_family"] == "c" and r["worst_task"] == "C"
    assert (r["wins"], r["ties"], r["losses"]) == (2, 1, 1)
    for k in (1, 2):
        deleted = [sum(a)/(4-k) for a in combinations(d, 4-k)]
        assert r[f"without{k}_low"] == pytest.approx(min(deleted))
        assert r[f"without{k}_high"] == pytest.approx(max(deleted))
    # Resample family counts once, then add all terms without matrix multiplication.
    draws = np.random.default_rng(266083).multinomial(4, [.25]*4, size=50_000)
    samples = sum(draws[:, i]*v for i, v in enumerate(d)) / 4
    costs = sum(draws[:, i]*v for i, v in enumerate(ratio)) / 4
    level = 1-.05/3
    assert r["upper_level"] == pytest.approx(level)
    assert [r["low"], r["high"], r["upper"]] == pytest.approx(
        np.percentile(samples, [2.5, 97.5, 100*level]))
    assert r["p95_upper"] == pytest.approx(np.quantile(costs, level))
    rank = only(read(tmp_path, "ranking"), method="u")
    assert float(rank["rank"]) == pytest.approx((1+2+1+1.5)/4)
    assert float(only(read(tmp_path, "tasks"), task="A", method="u")["loss"]) == pytest.approx(.45)
    assert float(only(read(tmp_path, "families"), family="ab", method="u")["loss"]) == pytest.approx(.46)
    slices = read(tmp_path, "slices")
    for group in ("p=1-10", "p=11-50", "p=51-100", "p=101-500", "p>500",
                  "temporal=1", "grouped=1"):
        assert only(slices, slice=group, method="u")["tasks"] == "1"
    assert only(slices, slice="categorical=1", method="u")["families"] == "2"
    assert not (tmp_path / "frontier.csv").exists()
    assert stats.decide_s(pairs, "c", "u") == "c"  # worst regression > .025


def test_failure_retained_and_no_latency_claim(tmp_path):
    rows = panel()
    rows[1].update(status="timeout", loss=.05, cpu=20)
    rows[0].update(auc=None, ap="")
    rows[1].update(auc=None, ap="")
    pairs = stats.summarize(rows, "D", tmp_path)
    r = only(pairs, candidate="u")
    assert r["failures"] == 1
    assert r["mean"] == pytest.approx((.05-.40)/3/2/4)
    assert math.isnan(r["p95_upper"])
    assert stats.select_c(rows, eligible=["u", "c"]) == "c"
    coverage = read(tmp_path, "coverage")
    assert {v["common_folds"] for v in coverage} == {"6"}
    assert float(only(coverage, method="u")["common_loss"]) == pytest.approx(
        ((.475+.47)/2+.55+.49+.50)/4)
    rank = read(tmp_path, "ranking")
    assert only(rank, method="c")["n_auc"] == "6"
    assert float(only(rank, method="u")["total_cpu"]) == pytest.approx(32.)
    assert only(rank, method="u")["pareto_cpu"] == "False"
    assert only(read(tmp_path, "pairs"), candidate="u")["p95_ratio"] == ""


def test_csv_replay_parsed_types_paired_latency_and_tolerance(tmp_path):
    rows = panel()
    for r in rows:
        if r["method"] == "c" and r["task"] == "A":
            r["p95"] = 3.
        if r["method"] == "u" and r["task"] == "E":
            r["loss"] += 5e-13
    expected = [(r["mode"], r["task"], r["fold"], r["method"]) for r in rows]
    with (tmp_path/"folds.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (tmp_path/"folds.csv").open(encoding="utf-8", newline="") as stream:
        pairs = stats.summarize(csv.DictReader(stream), "D", tmp_path, expected=expected)
    r = only(pairs, candidate="u")
    # Average family ratios, with A/B combined before division.
    assert r["p95_ratio"] == pytest.approx((.7/2 + .5 + .9 + .6)/4)
    assert (r["wins"], r["ties"], r["losses"]) == (2, 1, 1)
    assert float(only(read(tmp_path, "families"), family="e", method="u")["rank"]) == 1.5
    assert only(read(tmp_path, "ranking"), method="u")["pareto_p95"] == "True"
    stats.summarize(list(reversed(rows)), "D", tmp_path/"typed")
    for report in (tmp_path/"typed").glob("*.csv"):
        assert report.read_bytes() == (tmp_path / report.name).read_bytes()


def test_mode_rosters_single_family_and_empty_common(tmp_path):
    rows = [row("c"), row("a", status="fallback"), row("c", mode="six", p95=None, rss=None)]
    pairs = stats.summarize(rows, "D", tmp_path)
    assert len(pairs) == 2 and math.isnan(pairs[0]["upper"])
    assert only(read(tmp_path, "coverage"), method="c", mode="budget")["common_loss"] == ""
    assert only(read(tmp_path, "ranking"), mode="six")["pareto_p95"] == "False"
    assert stats.decide_s([], "c", "c") == "c"
    assert stats.summarize([row()], "S", tmp_path / "identity") == []
    assert read(tmp_path / "identity", "pairs") == []


@pytest.mark.parametrize("change", [
    lambda a: a.pop(),
    lambda a: a.append(a[-1]),
    lambda a: a[0].update(p=3),
    lambda a: a[0].update(panel="S"),
    lambda a: a[0].update(status="timeout", loss=None),
    lambda a: a[0].update(loss=math.inf),
    lambda a: a[1].update(auc=1.5),
    lambda a: a[0].update(cpu=-1),
])
def test_bad_input_rejected(tmp_path, change):
    rows = panel()
    change(rows)
    with pytest.raises(ValueError):
        stats.summarize(rows, "D", tmp_path)
    assert not list(tmp_path.iterdir())


def test_complete_task_or_method_vanishing(tmp_path):
    rows = panel()
    expected = [(r["mode"], r["task"], r["fold"], r["method"]) for r in rows]
    for key, value in (("task", "E"), ("method", "u")):
        subset = [r for r in rows if r[key] != value]
        with pytest.raises(ValueError, match="lock"):
            stats.summarize(subset, "D", tmp_path, expected=expected)
    with pytest.raises(ValueError, match="Missing candidates"):
        stats.select_c(rows, eligible=["c", "other"])


def test_d_tiebreaks_and_parity_roster():
    rows = [row("library", loss=.1), row("best", loss=.4, p95=5.),
            row("slow", loss=.4001, p95=1.), row("heavy", loss=.4001, p95=.5, rss=110.),
            row("large", loss=.4004, p95=.5, models=6), row("b", loss=.4002, p95=.5, models=3),
            row("a", loss=.4005, p95=.5, models=3), row("fast", loss=.4006, p95=.01)]
    choices = [r["method"] for r in rows[1:]]
    assert stats.select_c(rows, eligible=choices) == "a"
    rows[-2].update(p95=None)
    with pytest.raises(ValueError, match="Incomplete"):
        stats.select_c(rows, eligible=choices)
    registered = json.loads((stats.HERE / "candidates.json").read_bytes())["candidates"]
    full = [row(c["id"], loss=.4 if c["eligible"] else .1) for c in registered]
    assert stats.select_c(full) in {c["id"] for c in registered if c["eligible"]}


def test_frontier_requires_equal_coverage_and_no_failures(tmp_path):
    rows = [row("a", loss=.6), row("b", loss=.5),
            row("a", mode="short", loss=.4, cpu=.1, status="fallback"),
            row("a", mode="long", loss=.45, cpu=3.0)]
    stats.summarize(rows, "D", tmp_path)
    frontier = read(tmp_path, "frontier")
    point = only(frontier, candidate="a", reference="b")
    assert point["mode"] == "long" and float(point["cpu_ratio"]) == pytest.approx(1.5)
    rows.append(row("a", "y", mode="long"))
    stats.summarize(rows, "D", tmp_path)
    assert only(read(tmp_path, "frontier"), candidate="a", reference="b")["feasible"] == "0"


def test_replacement_and_noninferiority_boundaries(tmp_path):
    rows = [row(k, t, p95=.7 if k == "u" else 1.) for t in ("a", "b", "c") for k in ("c", "u")]
    pairs = stats.summarize(rows, "S", tmp_path)
    r = only(pairs, candidate="u")
    assert stats.decide_s(pairs, "c", "u") == "u"
    for overrides in (dict(upper=.0005), dict(p95_upper=.8001), dict(worst=.0251),
                      dict(reference_failures=1), dict(upper_level=.95)):
        assert stats.decide_s([{**r, **overrides}], "c", "u") == "c"
    rows[1]["p95"] = ""
    pairs = stats.summarize(rows, "S", tmp_path)
    assert stats.decide_s(pairs, "c", "u") == "c"
    for x in rows:
        if x["method"] == "u":
            x["loss"] -= .002
    pairs = stats.summarize(rows, "S", tmp_path)
    assert stats.decide_s(pairs, "c", "u") == "u"
    assert stats.decide_s([{**only(pairs, candidate="u"), "upper":0.}], "c", "u") == "c"
    with pytest.raises(ValueError):
        stats.decide_s([], "c", "u")


def test_h_requires_power_and_all_three_comparisons(tmp_path):
    methods = ["catboost", "lightgbm", "xgboost"]
    rows = [row(m, str(j), loss=.48+.005*j if m == "c" else .50)
            for m in [*methods, "c"] for j in range(3)]
    d = stats.summarize(rows, "D", tmp_path/"d")
    plan = stats.power_plan(d, "c")
    z = NormalDist().inv_cdf(1-.05/3)+NormalDist().inv_cdf(.8)
    assert plan["required"] == math.ceil((.005*z/.001)**2)
    assert not stats.decide_h(d, "c", required=3)["passed"]  # wrong upper level
    h = stats.summarize(rows, "H", tmp_path/"h")
    assert only(h, candidate="c", reference="lightgbm")["sign_p"] == pytest.approx(.25)
    for required in (None, plan["required"]):
        decision = stats.decide_h(h, "c", required=required)
        assert decision["passed"] and decision["descriptive_only"] and not decision["superiority"]
    assert stats.decide_h(h, "c", required=3)["superiority"]
    only(h, candidate="c", reference="catboost")["mean"] = -.0009
    assert not stats.decide_h(h, "c", required=3)["superiority"]
    with pytest.raises(ValueError):
        stats.decide_h([r for r in h if r["reference"] != "catboost"], "c", required=3)
