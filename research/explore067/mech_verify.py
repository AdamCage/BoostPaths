"""Independent stdlib cross-check of all 067 simulated risk intervals."""

import csv
import gzip
from collections import defaultdict
from itertools import product
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
REPS = range(10700, 10828)
LAWS = ("xor", "switch", "shift", "step", "linear", "noise")
PRIMARY = {"FinalFresh", "FinalAlways"}
# Two-sided Student t quantiles with 127 degrees of freedom.
CRITICAL = {0.975: 2.2682874284738586, 0.95: 1.9788195346805206}


def table(path):
    with (HERE / path).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check():
    raw = {}
    with gzip.open(HERE / "mech_rows.csv.gz", "rt", encoding="utf-8") as f:
        for a in csv.DictReader(f):
            key = int(a["repeat"]), int(a["B"]), a["law"]
            assert key not in raw
            raw[key] = a
    assert raw.keys() == set(product(REPS, (64, 128), LAWS))
    effects = table("mech_effects.csv")
    seen = set()
    counts = defaultdict(int)
    for row in effects:
        law, n = row["law"], int(row["B"])
        left, right = row["left"], row["right"]
        key = law, n, left, right
        assert key not in seen
        seen.add(key)
        main = left == "Blend" and right in PRIMARY and n == 0 and law == "three"
        level = 0.975 if main else 0.95
        assert row["primary"] == str(main) and float(row["level"]) == level
        assert int(row["n"]) == 128
        counts[main] += 1
        laws = LAWS[:3] if law == "three" else [law]
        sizes = (64, 128) if not n else [n]
        d = []
        for r in REPS:
            vals = (raw[(r, b, k)] for b, k in product(sizes, laws))
            d.append(mean(float(a[left]) - float(a[right]) for a in vals))
        m = mean(d)
        half = CRITICAL[level] * stdev(d) / sqrt(len(d))
        assert abs(float(row["delta"]) - m) < 1.0e-12
        assert abs(float(row["lo"]) - m + half) < 1.0e-12
        assert abs(float(row["hi"]) - m - half) < 1.0e-12
        assert int(row["wins"]) == sum(x < -1.0e-12 for x in d)
    assert counts == {True: 2, False: 271}
    print(len(raw), "conditions and", len(effects), "paired contrasts verified")


if __name__ == "__main__":
    check()
