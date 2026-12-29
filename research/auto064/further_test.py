"""Reproduce the second public panel via csv, tuple keys and dictionaries."""

import csv
from collections import Counter, defaultdict
from hashlib import sha256

import further64 as catalogue
import numpy as np

EXPECTED = [
    "cars04",
    "lego",
    "hawks",
    "ames",
    "windsor",
    "pima",
    "injury",
    "creditcard",
    "autobi",
    "jtrain2",
    "jobs",
    "charity",
]


def _raw(spec, sources):
    rows = []
    for key in spec.sources.split():
        path = catalogue.CACHE / (key.split("/")[-1] + ".csv")
        assert sha256(path.read_bytes()).hexdigest() == sources[key]["sha256"]
        with path.open(encoding="utf-8", newline="") as stream:
            data = list(csv.DictReader(stream))
        assert len(data) == int(sources[key]["rows"])
        assert len({r["rownames"] for r in data}) == len(data)
        rows.extend(data)
    if spec.unit:
        units = [r[spec.unit].strip().casefold() for r in rows]
        counts = Counter(units)
        rows = [
            row
            for row, key in zip(rows, units)
            if key not in {"", "na", "?"} and counts[key] == 1
        ]
    if spec.name == "creditcard":
        rows = [r for r in rows if 18 <= float(r["age"]) <= 100]
    return rows


def _encode(rows, spec):
    x, y = [], []
    inputs = [*spec.numeric.split(), *spec.factors]
    assert len(set(inputs)) == len(inputs)
    assert not {spec.target, "rownames", spec.unit}.intersection(inputs)
    for row in rows:
        if any(row[key] in {"", "NA", "?", "NaN"} for key in inputs + [spec.target]):
            continue
        if spec.name == "cars04" and float(row["ncyl"]) <= 0:
            continue
        vector = [float(row[field]) for field in spec.numeric.split()]
        for field, categories in spec.factors.items():
            idx = categories.index(row[field])
            if len(categories) == 2:
                vector.append(float(idx))
            else:
                vector.extend(float(j == idx) for j in range(len(categories)))
        x.append(tuple(vector))
        y.append(spec.labels.index(row[spec.target]))
    for feature in zip(*x):
        bounds = [
            sorted(v for v, label in zip(feature, y) if label == k) for k in (0, 1)
        ]
        assert bounds[0][-1] >= bounds[1][0] and bounds[1][-1] >= bounds[0][0]
    return x, y


def verify():
    audit = list(catalogue._load(audit=True))
    with (catalogue.HERE / "further_sources.csv").open(
        encoding="utf-8", newline=""
    ) as f:
        sources = {r["source"]: r for r in csv.DictReader(f)}
    assert len(sources) == 14 and len(audit) == len(catalogue.SPECS) == 13
    ready = catalogue.panels()
    assert [t[0] for t in ready] == EXPECTED
    accepted = {name: (x, y) for name, x, y in ready}
    sensitive = []
    for i, ((name, actual_x, actual_y), stats) in enumerate(audit, 1):
        spec = catalogue.SPECS[i - 1]
        assert spec.name == stats["name"] == name
        rows = _raw(spec, sources)
        assert len(rows) == stats["eligible"]
        x, y = _encode(rows, spec)
        assert len(x) == stats["complete"]
        first = {}
        labels = defaultdict(set)
        for j in np.random.default_rng([640514, i, 0]).permutation(len(x)):
            first.setdefault(x[j], j)
            labels[x[j]].add(y[j])
        assert len(first) == stats["unique"]
        assert sum(len(s) == 2 for s in labels.values()) == stats["conflicts"]
        keep = sorted(first.values())
        if len(keep) > 3000:
            rng = np.random.default_rng([640514, i, 1])
            keep = sorted(rng.choice(keep, 3000, replace=False))
        a = np.array([x[j] for j in keep], dtype="<f8")
        b = np.array([y[j] for j in keep], dtype="i1")
        assert sha256(a.tobytes() + b.tobytes()).hexdigest() == stats["sha256"]
        assert a.shape == (stats["n"], stats["p"]) and b.sum() == stats["ones"]
        assert actual_x.flags.c_contiguous and actual_x.dtype == np.float64
        assert actual_y.dtype == np.int64 and actual_y.shape == (len(a),)
        assert np.isfinite(a).all() and len(set(map(tuple, a))) == len(a)
        assert np.array_equal(a, actual_x) and np.array_equal(b, actual_y)
        assert 328 <= len(a) <= 3000 and 2 <= a.shape[1] <= 64
        assert min(b.sum(), len(b) - b.sum()) >= 10
        share = len(first) / len(x)
        assert (share < 0.8) == bool(stats["sensitive"])
        if share < 0.2:
            assert name == "computers" and stats["status"] == "compression"
            assert name not in accepted
            continue
        assert stats["status"] == "include"
        assert np.array_equal(a, accepted[name][0])
        assert np.array_equal(b, accepted[name][1])
        if share < 0.8:
            sensitive.append(name)
    assert sensitive == ["autobi", "charity"]
    assert sum(len(x) for x, _ in accepted.values()) == 13114
    print("verified 14 CSV files, 12 panels, 1 exclusion and 2 sensitivity flags")


if __name__ == "__main__":
    verify()
