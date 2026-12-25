"""Validate the separate three-period sensitivity table using pairwise distances."""
from collections import defaultdict
import csv
import gzip
from itertools import combinations
from math import sqrt
from statistics import mean

import numpy as np

from boostpaths.penalty_later import ROOT, build


def test_three_period_means():
    expected = defaultdict(lambda: defaultdict(list))
    def key(r):
        return r["source"], int(r["n"]), r["mode"], r["method"]
    with gzip.open(ROOT / "runs.csv.gz", "rt", newline="") as f:
        for r in csv.DictReader(f):
            v = []
            for field in ("loss", "auc"):
                scores = [float(r[p+"_"+field]) for p in ("validation", "test", "holdout")]
                v.append(sqrt(sum((a-b)**2 for a, b in combinations(scores, 2)))/3)
            expected[key(r)][r["window"]].append(v)
    def value(k, i):
        return mean(mean(v[i] for v in group) for group in expected[k].values())
    with open(ROOT / "later.csv", newline="") as f:
        actual = list(csv.DictReader(f))
    assert len(actual) == len(expected) == 144
    assert {key(r) for r in actual} == set(expected)
    for r in actual:
        k = key(r)
        for i, name in enumerate(("S_later", "auc_sd_later")):
            base = value((*k[:3], "lightgbm"), i)
            got = value(k, i)
            np.testing.assert_allclose([float(r[name]), float(r["delta_"+name])],
                                       [got, got-base], atol=1e-12, rtol=0.)
    assert build() == (ROOT / "later.csv").read_bytes()
