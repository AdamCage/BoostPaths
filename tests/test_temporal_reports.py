"""Numerical checks for the supplementary 041 presentations."""
import csv
import statistics
from itertools import combinations
from pathlib import Path

import pytest

from boostpaths import temporal_dashboard as dashboard
from boostpaths import temporal_ranking as ranking


FOLDER = Path("results/041")


def _rows(stem):
    with (FOLDER / f"{stem}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_calendar_is_offline_and_current():
    html = (FOLDER / "credit.html").read_bytes()
    assert html == dashboard.render(FOLDER)
    assert b"__REPORT__" not in html and b"https://" not in html
    assert b"<script src" not in html and b"fetch(" not in html
    data = dashboard.compact(FOLDER)
    assert set(data["monthly_keys"]) == {
        "source", "window", "method", "period", "month", "rate", "loss",
        "auc", "gini", "brier", "calibration", "slope",
    }
    for source, n, months in [("sba", 14, 36), ("prosper", 2, 18)]:
        for i in range(n):
            for method in ("free", "bounded", "conservative"):
                group = [r for r in data["monthly"] if r[:3] == [source, i, method]]
                assert len(group) == months
                assert [r[4] for r in group] == list(range(int(group[0][4]), int(group[0][4])+months))


def test_ranking_measures_are_averages_of_per_window_statistics():
    rows = list(ranking.summarize(FOLDER))
    assert ranking.table(rows) == (FOLDER / "ranking.csv").read_bytes()
    assert len(rows) == 8
    for result in rows:
        contrast = result["method"] == "C"
        stem, key = ("contrasts", "contrast") if contrast else ("windows", "method")
        selected = [r for r in _rows(stem) if r["source"] == result["source"]
                    and r["horizon"] == "far" and r[key] == result["method"]]
        scores = [[float(r[p+"_auc"]) for p in ("train", "validation", "test", "holdout")]
                  for r in selected]
        gaps = [t-h for t, _, _, h in scores]
        assert result["positive_gap"] == sum(g > 0 for g in gaps)
        assert result["train_minus_holdout"] == pytest.approx(statistics.mean(gaps))
        if contrast:
            assert result["absolute"] is None and result["spread"] is None
        else:
            assert result["absolute"] == pytest.approx(statistics.mean(abs(e-h) for _, _, e, h in scores))
            assert result["spread"] == pytest.approx(statistics.mean(map(statistics.pstdev, scores)))


def test_sensitivity_across_first_tree_types():
    def key(r):
        return r["source"], r["window"], r["method"], r["start"]

    gaps = {key(r): r for r in _rows("gaps") if r["horizon"] == "far"}
    traces = {key(r): r for r in _rows("first_step")}
    assert len(traces) == 384
    for r in traces.values():
        assert float(r["C"]) == pytest.approx(float(r["first_jump"]) + float(r["after_first"]))
        if int(r["first_leaves"]) == 1:
            assert float(r["first_mean"]) == pytest.approx(float(r["prior_logit"]))
    sensitivity = _rows("sensitivity")
    assert len(sensitivity) == 64
    for row in sensitivity:
        profiles = []
        pairs = 0
        for method in ("free", "bounded", "conservative"):
            group = [(row["source"], row["window"], method, str(i)) for i in range(8)]
            group.sort(key=lambda idx: float(traces[idx][row["attribute"]]))
            valid = [(a, b) for a, b in combinations(group, 2)
                     if row["same_type"] == "0" or
                     (traces[a]["first_leaves"] == "1") == (traces[b]["first_leaves"] == "1")]
            pairs += len(valid)
            profiles.append({k: statistics.mean(float(gaps[b][k])-float(gaps[a][k]) for a, b in valid)
                             for k in ("spread", "absolute")})
        assert pairs == int(row["pairs"])
        for k in ("spread", "absolute"):
            assert float(row[k]) == pytest.approx(statistics.mean(p[k] for p in profiles))
