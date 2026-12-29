"""Independent CSV and dictionary reconstruction of all accepted 068 academic panels."""

import csv
from collections import Counter

import numpy as np
from academic68 import CACHE, SOURCES, STATS, panels


def _read(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def _pick(vectors, i, k):
    chosen = {}
    for j in np.random.default_rng([680117, i, k]).permutation(len(vectors)):
        chosen.setdefault(vectors[j], j)
    return sorted(chosen.values())


def _rebuild(row, i):
    name = row["task"]
    data = _read(CACHE / (name + ".csv"))
    keys = Counter(r["rownames"] for r in data)
    assert "" not in keys and len(keys) == len(data)
    if name == "resumecall":
        assert all(r["ad_id"] for r in data)
        data = [data[j] for j in _pick([r["ad_id"] for r in data], i, 2)]
        assert len(data) == 1323
        data = [r for r in data if r["education"] != "0"]
    if name == "kakadu":
        data = [r for r in data if 1 <= int(r["future"]) <= 5]
    num, cat, target = row["numeric"].split(), row["categorical"].split(), row["target"]
    assert set(num).isdisjoint(cat) and target not in num + cat
    data = [
        r
        for r in data
        if all(r[c] not in {"", "NA", "unknown", "?"} for c in [*num, *cat, target])
    ]
    profiles = [tuple([float(r[k]) for k in num] + [r[k] for k in cat]) for r in data]
    picked = _pick(profiles, i, 0)
    if len(picked) > 3000:
        rng = np.random.default_rng([680117, i, 1])
        picked = sorted(rng.permutation(picked)[:3000])
    levels = [(c, level) for c in cat for level in sorted({r[c] for r in data})]
    x = np.array(
        [[float(r[k]) for k in num] + [r[c] == a for c, a in levels] for r in data]
    )
    y = np.array([[row["negative"], row["positive"]].index(r[target]) for r in data])
    assert len(set(profiles)) * 5 >= len(data)
    for indices in (range(len(y)), picked):
        for col in x[indices].T:
            a = col[y[indices] == 0]
            b = col[y[indices] == 1]
            assert min(a) <= max(b) and max(a) >= min(b)
    x = x[picked]
    return x[:, x.max(axis=0) != x.min(axis=0)], y[picked]


def check():
    sources, stats = _read(SOURCES), _read(STATS)
    assert [r["task"] for r in stats if r["status"] != "include"] == ["hghpat"]
    outputs = {name: (x, y) for name, x, y in panels()}
    assert list(outputs) == [r["task"] for r in sources if r["task"] != "hghpat"]
    for i, row in enumerate(sources, 1):
        name = row["task"]
        if name == "hghpat":
            data = _read(CACHE / "hghpat.csv")
            assert {r["year"] for r in data} == set("12345")
            assert any(float(r["pat"]) < 0 for r in data)
            continue
        x, y = outputs[name]
        ref_x, ref_y = _rebuild(row, i)
        np.testing.assert_array_equal(x, ref_x)
        np.testing.assert_array_equal(y, ref_y)
        n, p = x.shape
        assert x.dtype == np.float64 and y.dtype == np.int64
        assert x.flags.c_contiguous and y.flags.c_contiguous and np.isfinite(x).all()
        assert 256 <= n <= 3000 and 2 <= p <= 600
        assert min(Counter(y).values()) >= max(20, n / 20)
        assert len({tuple(v) for v in x}) == n
    print(
        f"Independent reconstruction passed for {len(outputs)} panels and one exclusion."
    )


if __name__ == "__main__":
    check()
