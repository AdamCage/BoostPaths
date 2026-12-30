"""Five published UCI sources with fixed, profile-disjoint partitions for 246.

From the project root run python -m research.capped246.uci --fetch once.
The default command verifies the local archives and all prepared arrays.
"""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "outputs/capped246/uci"
TASKS = ("fanrpm", "metropt", "pgcb", "i94flow", "ndvi")
SOURCES = {
    "fanrpm": (846, "accelerometer",
               "00557d031124defb8cebc6ae62cb1833e4cadde546c6c2b1997a8925d92816b0"),
    "metropt": (791, "metropt+3+dataset",
                "aab991a970e58210de853bb8078ce0e63abb4d9412fdc5c79792dae3d8e1721a"),
    "pgcb": (1175, "pgcb+hourly+generation+dataset+(bangladesh)",
             "056152d333735c27b88eec0192d4ce3dba80a61b6fc92ac62c00cf592609fb4b"),
    "i94flow": (492, "metro+interstate+traffic+volume",
                "b99aeabcbd6cc86f642da3a79d90883425798f58abd3b3302da2fa19dda73768"),
    "ndvi": (400, "crowdsourced+mapping",
             "91d3732149ceb5b1ee8c85959c0124f3e9243364cfa85626049cfe8f15192eb7"),
}
CHANNELS = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current"]
POWER = ["generation_mw", "demand_mw", "gas", "liquid_fuel", "coal", "hydro"]
WEATHER = ["temp", "rain_1h", "snow_1h", "clouds_all"]
EXPECTED = {
    "fanrpm": "a9dca012f7553b202d68ec6fd5c5048d25214dd52efd4df7c1f062102d29ccf9",
    "metropt": "e0514594f0171d38af22ca3e0e5391bce6e1f250933a929aa10d54c24e9ee4c6",
    "pgcb": "f6026aba977df49df4298e9abb48b2f537150799c7ae38b4044eeecc64a4db8d",
    "i94flow": "42d6d7eed491e2a01437452232f7815834fa3f5fdc5f2525dc75985e37a5d4b6",
    "ndvi": "1c159459c245213c31ab40b063f88136e9101aab8710c5905ac25c5d60e8f454",
}


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _file(task):
    return CACHE / f"{SOURCES[task][0]}.zip"


def _verify(task, path):
    h = sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024**2):
            h.update(chunk)
    _check(h.hexdigest() == SOURCES[task][2], f"Wrong source SHA-256 for {task}")


def fetch(task):
    path = _file(task)
    if path.exists():
        _verify(task, path)
        return
    code, name, _ = SOURCES[task]
    url = f"https://archive.ics.uci.edu/static/public/{code}/{name}.zip"
    CACHE.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=CACHE, delete=False) as handle:
        temp = Path(handle.name)
    try:
        with urlopen(url, timeout=300) as src, temp.open("wb") as stream:
            while chunk := src.read(1024**2):
                stream.write(chunk)
        _verify(task, temp)
        try:
            path.hardlink_to(temp)
        except FileExistsError:
            _verify(task, path)
    finally:
        temp.unlink(missing_ok=True)


def _fan(z):
    with z.open("accelerometer (1).csv") as src:
        f = pd.read_csv(src)
    counts = f.groupby(["pctid", "wconfid"]).size()
    _check(len(counts) == 51 and counts.eq(3000).all() and set(f.wconfid) == {1, 2, 3}
           and set(f.pctid) == set(range(20, 101, 5)), "Fan trials changed")
    # All three configurations and all samples at a given speed stay together.
    part = np.zeros(len(f), dtype=np.int8)
    part[f.pctid.isin([35, 55, 75, 95])] = 1
    part[f.pctid.isin([25, 45, 65, 85])] = 2
    return f[["pctid", "x", "y", "z"]].to_numpy(), f.wconfid.to_numpy() == 3, part


def _periods(start, end, windows):
    """Both observations, including the response horizon, must be in one window."""
    _check((end >= start).all(), "Negative horizon")
    part = np.full(len(start), -1, dtype=np.int8)
    for k, (lower, upper) in enumerate(windows):
        select = (start >= pd.Timestamp(lower)) & (end < pd.Timestamp(upper))
        _check((part[select] == -1).all(), "Overlapping windows")
        part[select] = k
    return part


def _metro(z):
    with z.open("MetroPT3(AirCompressor).csv") as src:
        frame = pd.read_csv(src, usecols=["timestamp", *CHANNELS, "DV_eletric"])
    t = pd.DatetimeIndex(pd.to_datetime(frame.timestamp, format="%Y-%m-%d %H:%M:%S"))
    _check(len(t) == 1516948 and t.is_monotonic_increasing and t.is_unique
           and set(frame.DV_eletric) == {0, 1}, "Unexpected MetroPT archive")
    # Sample first, independent of both readings and outcomes. Never bridge outages.
    a = np.arange(0, len(t), 10)
    b = t.searchsorted(t[a]+pd.Timedelta(seconds=60))
    a, b = a[b < len(t)], b[b < len(t)]
    valid = (t[b]-t[a]) < pd.Timedelta(seconds=75)
    a, b = a[valid], b[valid]
    part = _periods(t[a], t[b], [("2020-02-01", "2020-06-01"),
                                 ("2020-06-02", "2020-07-14"),
                                 ("2020-07-15", "2020-09-01")])
    return frame.iloc[a][CHANNELS].to_numpy(), frame.DV_eletric.to_numpy()[b], part


def _power_frame(z):
    """Read only fixed worksheet cells A:H. No formulas, macros or free text."""
    with ZipFile(BytesIO(z.read("PGCB_date_power_demand.xlsx"))) as book:
        strings = [si[0].text for si in ElementTree.fromstring(book.read("xl/sharedStrings.xml"))]
        xml = book.read("xl/worksheets/sheet1.xml")
    # A holds Excel serial dates. B:H are shared strings even for numeric values.
    # This intentionally narrow parser requires an exact SHA and consecutive cells.
    pattern = rb'<c r="([A-H])(\d+)"([^>]*)><v>([^<>]*)</v></c>'
    head, data = [], np.empty((92650, 8))
    count = 0
    for m in re.finditer(pattern, xml):
        i, j = divmod(count, 8)
        col, row, attr, token = m.groups()
        if col[0] != 65+j or int(row) != i+1:
            raise ValueError("Unexpected PGCB layout")
        value = strings[int(token)] if b't="s"' in attr else token
        if i == 0:
            head.append(value)
        else:
            data[i-1, j] = float(value)
        count += 1
    _check(count == 92651*8 and head == ["datetime", *POWER[:2], "load_shedding", *POWER[2:]]
           and np.isfinite(data).all(), "Unexpected PGCB columns")
    seconds = np.rint(data[:, 0]*86400).astype("int64")
    t = pd.DatetimeIndex(pd.to_datetime(seconds, unit="s", origin="1899-12-30"))
    f = pd.DataFrame(data[:, 1:], index=t, columns=head[1:])
    return f[(seconds % 3600 == 0) & ~t.duplicated(keep=False)].sort_index()


def _pgcb(z):
    f = _power_frame(z)
    t = f.index
    future = t + pd.Timedelta(days=1)
    target = f.load_shedding.reindex(future).to_numpy()
    part = _periods(t, future, [("2022-01-01", "2024-01-01"),
                                ("2024-01-08", "2024-09-01"),
                                ("2024-09-08", "2025-06-18")])
    # Input-side consistency only. A missing follow-up is not a negative label.
    ok = (f.generation_mw.between(1, 30000) & f.demand_mw.between(1, 30000)
          & f[POWER[2:]].ge(0).all(axis=1)
          & f[POWER[2:]].le(f.generation_mw, axis=0).all(axis=1))
    part[~ok.to_numpy() | ~np.isfinite(target)] = -1
    x = np.column_stack((f[POWER].to_numpy(), t.month, t.day_of_week, t.hour))
    return x, target > 0, part


def _traffic(z):
    with z.open("Metro_Interstate_Traffic_Volume.csv.gz") as src:
        f = pd.read_csv(src, compression="gzip", keep_default_na=False)
    cols = [*WEATHER, "holiday", "traffic_volume"]
    by_hour = f.groupby("date_time", sort=True)[cols]
    unique = by_hour.nunique()
    _check(len(f) == 48204 and len(unique) == 40575
           and unique.traffic_volume.eq(1).all(), "Ambiguous traffic counts")
    # Some hours have multiple weather descriptions. Discard inconsistent inputs.
    f = by_hour.first().loc[unique.eq(1).all(axis=1)]
    f = f[(f.temp > 0) & f.rain_1h.between(0, 1000)]
    t = pd.DatetimeIndex(pd.to_datetime(f.index, format="%Y-%m-%d %H:%M:%S"))
    part = _periods(t, t, [("2012-01-01", "2017-01-01"),
                            ("2017-01-08", "2018-01-01"),
                            ("2018-01-08", "2019-01-01")])
    x = np.column_stack((f[WEATHER].to_numpy(), f.holiday.ne("None").astype(int),
                         t.month, t.day_of_week, t.hour))
    return x, f.traffic_volume.to_numpy() >= 3600, part


def _mapping(z):
    with z.open("training.csv") as f, z.open("testing.csv") as g:
        train, test = pd.read_csv(f), pd.read_csv(g)
    _check((train.shape, test.shape) == ((10545, 29), (300, 29))
           and train.columns.equals(test.columns) and train.columns[:2].tolist() == ["class", "max_ndvi"],
           "Unexpected mapping files")
    frame = pd.concat([train, test], ignore_index=True)
    x = frame.iloc[:, 2:].to_numpy()
    _check(np.array_equal(x.max(axis=1), frame.max_ndvi.to_numpy()), "Unexpected NDVI maximum")
    profiles, ids = np.unique(x[:len(train)], axis=0, return_inverse=True)
    order = np.random.default_rng(246400).permutation(len(profiles))
    part = np.full(len(frame), 2, dtype=np.int8)
    part[:len(train)] = np.isin(ids.ravel(), order[:(len(profiles)+4)//5])
    return x, frame["class"].eq("impervious").to_numpy(), part


READERS = dict(zip(TASKS, (_fan, _metro, _pgcb, _traffic, _mapping), strict=True))


def _finish(task, x, y, part):
    keep = part >= 0
    x = np.ascontiguousarray(x[keep], dtype=np.float64)
    x[x == 0.] = 0.
    y, part = np.asarray(y)[keep], part[keep]
    _check(x.ndim == 2 and 4 <= x.shape[1] <= 70 and len(x) >= 5000 and np.isfinite(x).all()
           and set(part) == {0, 1, 2} and set(y) == {0, 1}, "Invalid feature matrix or labels")
    # Assign exact shared profiles to the latest block, preserving multiplicity there.
    rows = x.view(np.dtype((np.void, x.itemsize*x.shape[1]))).ravel()
    profiles, ids = np.unique(rows, return_inverse=True)
    last = np.full(len(profiles), -1, dtype=np.int8)
    np.maximum.at(last, ids, part)
    eligible = np.flatnonzero(part == last[ids])
    order = np.random.default_rng(246000 + SOURCES[task][0]).permutation(eligible)
    x, y, part = x[order], y[order].astype(np.int64), part[order]
    idx = tuple(np.flatnonzero(part == j).astype(np.int64) for j in range(3))
    _check(all(len(i) >= 32 and set(y[i]) == {0, 1} for i in idx), "Degenerate partition")
    return x, y, *idx


def digest(*arrays):
    checksum = sha256()
    for a in arrays:
        checksum.update(str((a.shape, a.dtype.str)).encode())
        checksum.update(np.ascontiguousarray(a).view("u1"))
    return checksum.hexdigest()


def load(task):
    """All rows followed by disjoint fit, validation and test indices."""
    if task not in TASKS:
        raise ValueError("Unknown 246 UCI source")
    path = _file(task)
    _verify(task, path)
    with ZipFile(path) as archive:
        prepared = READERS[task](archive)
    result = _finish(task, *prepared)
    _check(digest(*result) == EXPECTED[task], f"Prepared data changed for {task}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Download missing archives from UCI")
    args = parser.parse_args()
    for task in TASKS:
        if args.fetch:
            fetch(task)
        x, y, *indices = load(task)
        print(task, x.shape, [(len(a), int(y[a].sum())) for a in indices], digest(x, y, *indices))


if __name__ == "__main__":
    main()
