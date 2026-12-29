"""Verify raw files, label conventions and the selection of unique profiles in 065."""

import csv
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import panel65 as panel


def _read(name):
    with (panel.HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _check_download():
    # A corrupt private copy must never be accepted or overwritten as a valid file.
    row = next(r for r in _read("panel_sources.csv") if r["task"] == "wilt")
    cache = panel.CACHE
    with TemporaryDirectory(dir=cache) as td:
        panel.CACHE = Path(td)
        try:
            (panel.CACHE / row["filename"]).write_bytes(b"corrupt")
            try:
                panel._files(row)
            except ValueError as exc:
                assert "SHA-256 mismatch" in str(exc)
            else:
                raise AssertionError("corrupt source accepted")
        finally:
            panel.CACHE = cache


def _check_fields(name, x, y):
    if name == "adgeom":
        assert x.shape == (3279, 9)
        assert np.isin(x[:, 4:] % 1, [0]).all()
    if name == "secom":
        assert x.shape == (1567, 590) and y.sum() == 104
        assert np.isnan(x).sum() == 41951
        codes = [int(row.split()[0]) for row in panel._member(179, "secom_labels.data")]
        assert np.array_equal(y, np.array(codes) == 1)
    if name == "madelon":
        assert x.shape == (2000, 500) and y.sum() == 1000
    if name == "wilt":
        assert x.shape == (500, 5) and y.sum() == 187
    if name == "climate":
        assert x.shape == (540, 18) and y.sum() == 46
        assert x.min() >= 0 and x.max() <= 1
    if name == "steel":
        raw = np.array(
            [
                list(map(float, row.split()))
                for row in panel._member(198, "Faults.NNA")
                if row.strip()
            ]
        )
        assert np.array_equal(raw[:, -1], y)
        assert np.array_equal(raw[:, 4:-7], x)
    if name == "miniboone":
        n1, n0 = map(int, panel._member(199, "MiniBooNE_PID.txt").readline().split())
        assert x.shape == (n1 + n0, 50)
        assert y[:n1].all() and not y[n1:].any()
        assert not np.any(x == -999)
    if name == "poland":
        assert x.shape == (7027, 64) and y.sum() == 271
    if name == "dota":
        assert x.shape == (92650, 113) and (x.sum(axis=1) == 0).all()
        assert (np.abs(x).sum(axis=1) == 10).all()
    if name == "scania":
        assert x.shape == (60000, 170) and y.sum() == 1000
    if name == "twbank":
        assert x.shape == (6819, 93) and y.sum() == 220
    if name == "sports":
        assert x.shape == (996, 54) and y.sum() == 365
    if name == "crowdfund":
        raw = pd.read_csv(panel._member(1025, "turkishCF.csv"), sep=";")
        owners = raw.proje_sahibi.str.strip().str.casefold()
        valid = ~owners.duplicated(keep=False) & ~raw.id.duplicated(keep=False)
        assert np.array_equal(raw.loc[valid, "basari_durumu"].eq("başarılı"), y)
        assert x.shape == (1420, 27)
        assert np.array_equal(raw.loc[valid, ["yil", "hedef_miktari"]], x[:, :2])
    if name == "roads23":
        assert x.shape == (96240, 39) and np.all(x[:, 1:].sum(axis=1) == 6)
        assert x[:, 0].min() >= 0 and x[:, 0].max() < 1440
    if name == "airports":
        assert x.shape == (28594, 7)
        assert np.all(x[:, 3] >= 1) and np.isin(x[:, -1], [0, 1]).all()


def _rebuild(i, name, stats):
    # Share parsers. Independently reconstruct row groups via keyed bytes,
    # avoiding NumPy structured unique and checking both labels in each group.
    x, y = getattr(panel, "_" + name)()
    x = np.array(x, dtype="<f8", order="C", copy=True)
    y = np.asarray(y, dtype=np.int64)
    _check_fields(name, x, y)
    assert len(x) == int(stats["eligible"]) and np.isnan(x).sum() == int(
        stats["missing"]
    )
    if name in {"scania", "secom"}:
        x = np.nan_to_num(x, copy=False, nan=-1e15)
    else:
        good = np.isfinite(x).all(axis=1)
        x, y = x[good], y[good]
    assert len(x) == int(stats["complete"])
    assert set(y) == {0, 1}
    for label in [0, 1]:
        assert not np.any(x[y == label].max(axis=0) < x[y != label].min(axis=0))
    x[x == 0] = 0
    groups = {}
    conflicts = 0
    for j in np.random.default_rng([650117, i, 0]).permutation(len(x)):
        key = x[j].tobytes()
        prev = groups.get(key)
        if prev is None:
            groups[key] = (j, y[j])
        elif prev[1] != -1 and prev[1] != y[j]:
            groups[key] = (prev[0], -1)
            conflicts += 1
    assert conflicts == int(stats["conflicts"]) and len(groups) == int(stats["unique"])
    keep = sorted(v[0] for v in groups.values())
    del groups
    assert len(keep) >= 328 and len(keep) / len(x) >= 0.2
    assert (len(keep) / len(x) < 0.8) == bool(int(stats["sensitive"]))
    if len(keep) > 3000:
        rng = np.random.default_rng([650117, i, 1])
        keep = sorted(rng.choice(keep, size=3000, replace=False))
    a, b = x[keep], y[keep]
    digest = sha256(a.tobytes() + b.astype("i1").tobytes()).hexdigest()
    assert digest == stats["sha256"]
    assert a.shape == (int(stats["n"]), int(stats["p"]))
    assert int(b.sum()) == int(stats["ones"])
    assert min(np.bincount(b)) >= 10 and 2 <= a.shape[1] <= 600
    assert (a.shape[1] > 64) == bool(int(stats["high"]))
    return a, b


def verify():
    rows = _read("panel_stats.csv")
    accepted = [r["task"] for r in rows if r["status"] == "include"]
    loaded = panel.panels()
    assert [r[0] for r in loaded] == accepted
    results = {name: (x, y) for name, x, y in loaded}
    for i, stats in enumerate(rows, 1):
        name = stats["task"]
        if name not in results:
            continue
        x, y = results[name]
        assert x.flags.c_contiguous and x.dtype == np.float64 and y.dtype == np.int64
        a, b = _rebuild(i, name, stats)
        assert np.array_equal(x, a) and np.array_equal(y, b)
    _check_download()
    assert [r[0] for r in panel.panels(["wilt", "steel"])] == ["steel", "wilt"]
    print(
        "verified",
        len(loaded),
        "tables,",
        sum(len(x) for _, x, y in loaded),
        "profiles",
    )


if __name__ == "__main__":
    verify()
