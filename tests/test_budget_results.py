"""Independent checks on the calibration study's published records."""
from collections import Counter, defaultdict
import csv
from pathlib import Path

import pytest

from boostpaths.budget_report import evidence

ROOT = Path("results/013")


def read(name):
    with (ROOT / f"{name}.csv").open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def test_published_comparisons_and_receipt():
    simulated, public = evidence()
    assert len(simulated) == 4 and len(public) == 2
    assert simulated["localized"]["platt_50"]["expected"]["pairs"] == 96
    assert public["symmetric"]["50"]["pairs"] == 96


def test_each_comparison_uses_same_trees_and_paired_labels():
    def model(r):
        return r["dataset"],r["replicate"],r["mechanism"],r["method"]

    trials = defaultdict(list)
    for r in read("tuning"):
        trials[model(r)].append((float(r["val_loss"]),int(r["trial"])))
    assert len(trials) == 768 and all(sorted(i for _, i in v)==list(range(6)) for v in trials.values())
    counts, paired = Counter(), defaultdict(set)
    for r in read("metrics"):
        key = model(r)
        counts[key] += 1
        assert min(trials[key])[1] == int(r["trial"])
        paired[(*key[:2],r["budget"])].add((r["positives"],r["fallback"]))
        if r["fallback"]=="1":
            assert (float(r["intercept"]),float(r["slope"])) == (0.,1.)
        assert 0. <= float(r["auc"]) <= 1.
    assert len(counts) == 768 and set(counts.values()) == {13}
    assert len(paired) == 96*7 and all(len(v)==1 for v in paired.values())


def test_error_localization_and_area_reconstruction():
    masks = {}
    for r in read("noise"):
        n = 0 if r["mechanism"]=="clean" else 110
        flipped = list(map(int,r["indices"].split()))
        assert len(set(flipped)) == len(flipped) == n == int(r["total"])
        assert all(0 <= i < 550 for i in flipped)
        assert int(r["positive_before"])+int(r["zero_to_one"])-int(r["one_to_zero"]) == int(r["positive_after"])
        masks[r["dataset"],r["replicate"],r["mechanism"]] = r
    assert len(masks) == 384
    for (world,rep,mechanism),r in masks.items():
        if mechanism=="localized":
            other = masks[world,rep,"symmetric"]
            assert r["one_to_zero"] == other["one_to_zero"]
            assert int(r["area_count"]) >= int(other["area_count"])
    for r in read("metrics"):
        w = int(masks[r["dataset"],r["replicate"],r["mechanism"]]["test_area"])/1024
        expected = float(r["inside"])*w + float(r["outside"])*(1.-w)
        assert expected == pytest.approx(float(r["expected"]), abs=1e-14)
