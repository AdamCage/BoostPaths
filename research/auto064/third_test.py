"""Verify the frozen public panel independently with csv, tuples and dicts."""

import csv
from collections import Counter, defaultdict
from hashlib import sha256

import numpy as np
import third64 as panel

EXCLUDED = {"goldenrod": "ambiguous", "spotify": "size", "catholic": "compression"}


def _read(spec, src):
    path = panel.CACHE / (spec.sources.split("/")[-1] + ".csv")
    assert sha256(path.read_bytes()).hexdigest() == src["sha256"]
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == int(src["rows"]) == len({r["rownames"] for r in rows})
    if spec.unit:
        keys = [tuple(r[k].strip().casefold() for k in spec.unit.split()) for r in rows]
        counts = Counter(keys)
        rows = [
            r
            for r, key in zip(rows, keys)
            if counts[key] == 1 and not set(key).intersection({"", "na", "?"})
        ]
    if spec.name == "hotel":
        rows = [r for r in rows if r["meal"] != "Undefined"]
    if spec.name == "goldenrod":
        rows = [r for r in rows if r["Fate04"] != "u"]
        assert sum((r["Fate04"] == "f") != (r["Fly04"] == "y") for r in rows) == 6
    if spec.name == "placement":
        rows = [r for r in rows if r["Grade"] not in {"", "S", "I", "W"}]
        assert all(
            (r["CourseSuccess"] == "1") == (r["Grade"] in {"A+", "A", "A-", "B+", "B"})
            for r in rows
        )
    return rows


def _vectors(spec, rows):
    x, y = [], []
    fields = [*spec.numeric.split(), *spec.factors]
    assert len(set(fields)) == len(fields)
    assert not set(fields).intersection({"rownames", *spec.unit.split(), spec.target})
    for row in rows:
        if any(row[k] in {"", "NA", "?", "NaN"} for k in fields + [spec.target]):
            continue
        vector = [float(row[k]) for k in spec.numeric.split()]
        for field, categories in spec.factors.items():
            idx = categories.index(row[field])
            if len(categories) == 2:
                vector.append(float(idx))
            else:
                vector.extend(float(j == idx) for j in range(len(categories)))
        x.append(tuple(vector))
        y.append(spec.labels.index(row[spec.target]))
    for col in zip(*x):
        bounds = [sorted(v for v, label in zip(col, y) if label == i) for i in [0, 1]]
        assert bounds[0][-1] >= bounds[1][0] and bounds[1][-1] >= bounds[0][0]
    return x, y


def verify():
    audit = list(panel._load(audit=True))
    with (panel.HERE / "third_sources.csv").open(encoding="utf-8", newline="") as f:
        sources = {r["source"]: r for r in csv.DictReader(f)}
    assert len(audit) == len(sources) == len(panel.SPECS) == 17
    accepted = {name: (x, y) for name, x, y in panel.panels()}
    assert list(accepted) == [s.name for s in panel.SPECS if s.name not in EXCLUDED]
    sensitive = []
    for i, ((name, a, b), stats) in enumerate(audit, 1):
        spec = panel.SPECS[i - 1]
        assert name == stats["name"] == spec.name
        rows = _read(spec, sources[spec.sources])
        assert stats["eligible"] == len(rows)
        x, y = _vectors(spec, rows)
        assert stats["complete"] == len(x)
        representatives = {}
        labels = defaultdict(set)
        for j in np.random.default_rng([641104, i, 0]).permutation(len(x)):
            representatives.setdefault(x[j], j)
            labels[x[j]].add(y[j])
        assert stats["unique"] == len(representatives)
        assert stats["conflicts"] == sum(len(v) == 2 for v in labels.values())
        keep = sorted(representatives.values())
        share = len(keep) / len(x)
        if len(keep) > 3000:
            rng = np.random.default_rng([641104, i, 1])
            keep = sorted(rng.choice(keep, size=3000, replace=False))
        rx = np.array([x[j] for j in keep], dtype="<f8")
        ry = np.array([y[j] for j in keep], dtype="i1")
        assert stats["sha256"] == sha256(rx.tobytes() + ry.tobytes()).hexdigest()
        assert stats["ones"] == ry.sum() and (stats["n"], stats["p"]) == rx.shape
        assert a.flags.c_contiguous and a.dtype == np.float64 and b.dtype == np.int64
        assert np.isfinite(a).all() and len(set(map(tuple, a))) == len(a)
        assert np.array_equal(a, rx) and np.array_equal(b, ry)
        assert (share < 0.8) == bool(stats["sensitive"])
        assert (share < 0.2) == (name == "catholic")
        assert (len(keep) < 328) == (name == "spotify")
        assert stats["status"] == EXCLUDED.get(name, "include")
        if name in accepted:
            assert (
                328 <= len(a) <= 3000
                and 2 <= a.shape[1] <= 64
                and min(Counter(b).values()) >= 10
            )
            assert set(b) == {0, 1}
            assert np.array_equal(accepted[name][0], rx)
            assert np.array_equal(accepted[name][1], ry)
            if share < 0.8:
                sensitive.append(name)
    assert sensitive == ["bechdel", "cowles", "botswana"]
    assert len(accepted) == 14 and sum(len(x) for x, _ in accepted.values()) == 17727
    print(
        "verified 17 sources, 14 included panels, 3 exclusions and 3 sensitivity flags"
    )


if __name__ == "__main__":
    verify()
