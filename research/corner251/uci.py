"""Six UCI collections and three independent benchmarks for study 251. Network only on --fetch."""

import argparse
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd


CACHE = Path(__file__).resolve().parents[2] / "outputs/corner251/uci"
SOURCES = {
    "135.zip": ("https://archive.ics.uci.edu/static/public/135/pioneer+1+mobile+robot+data.zip",
                 "947f1314974d15ae3e58802392e82f6c3c9e262f96f740aa41011527eb90e08a"),
    "156.zip": ("https://archive.ics.uci.edu/static/public/156/calit2+building+people+counts.zip",
                 "19cc7b40a4c44defe674f409862785fd65534c78e9ac144582373ec35848a4f1"),
    "196.zip": ("https://archive.ics.uci.edu/static/public/196/localization+data+for+person+activity.zip",
                 "6660124b4d1fd98963c56a6804bbb0ca0c5ee12edc9b772c8a867148af20d0da"),
    "235.zip": ("https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip",
                 "9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff"),
    "256.zip": ("https://archive.ics.uci.edu/static/public/256/daily+and+sports+activities.zip",
                 "f42ad7744ecf14151c9fa3a86dfb5b24de9d7cb7ffe956ef5de242983459c77e"),
    "1158.zip": ("https://archive.ics.uci.edu/static/public/1158/high-resolution+load+dataset+from+smart+meters+across+various+cities+in+morocco.zip",
                  "04a9a3cc5addffbd0d2e2eac898b51065d7d9f7ea457c9c28dba6b703ca19021"),
    "taxis.csv": ("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/taxis.csv",
                   "08d6d71784dbaa2651fee37fc03389754194c05d72d2d19cbc2c799dea6ac09d"),
    "ETTh1.csv": ("https://raw.githubusercontent.com/zhouhaoyi/ETDataset/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small/ETTh1.csv",
                   "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066"),
    "epl2012.csv": ("https://raw.githubusercontent.com/footballcsv/england/master/2010s/2012-13/eng.1.csv",
                     "6450ffe16471c5fcb08a6295e0aeee67bf07d508380498da012a6c01a7ed56b4"),
    "epl2013.csv": ("https://raw.githubusercontent.com/footballcsv/england/master/2010s/2013-14/eng.1.csv",
                     "ab3deceac0904b808b7f365a6b437c2cdf1988a07d36ebec6153359eec5d344d"),
    "epl2014.csv": ("https://raw.githubusercontent.com/footballcsv/england/master/2010s/2014-15/eng.1.csv",
                     "fddf4682c65b46bb4a260457cd171e1081e267d65f9635042cdcb738103f0303"),
    "epl2015.csv": ("https://raw.githubusercontent.com/footballcsv/england/master/2010s/2015-16/eng.1.csv",
                     "9ea3995421b0b8cb4bb8cc86ceb0a158f60e815454bf491a8a64f7673adf5cbc"),
    "epl2016.csv": ("https://raw.githubusercontent.com/footballcsv/england/master/2010s/2016-17/eng.1.csv",
                     "46d3fb67e776f67e75c1268c2d06d76af2d65584cd8d335813cb7988d1e30423"),
    "epl2017.csv": ("https://raw.githubusercontent.com/footballcsv/england/master/2010s/2017-18/eng.1.csv",
                     "923927dec3d6856adc2806cfbf77bad00ba2e2822487b502953698afe95cf481"),
    "epl2018.csv": ("https://raw.githubusercontent.com/footballcsv/england/master/2010s/2018-19/eng.1.csv",
                     "31417f56df50ff9c227b1d19a72cc85feb6058d1ef6964c17a0f331c76ee2c7e"),
    "epl2019.csv": ("https://raw.githubusercontent.com/footballcsv/england/master/2010s/2019-20/eng.1.csv",
                     "745510c542bfe33526ce84a3be974351b0eb17e363fc187a448969a4f2db004f"),
}
FILES = {
    "moving": ("135.zip",), "calevent": ("156.zip",), "tagmotion": ("196.zip",),
    "kitchen": ("235.zip",), "cycling": ("256.zip",), "zonedemand": ("1158.zip",),
    "oiltemp": ("ETTh1.csv",), "nyctoll": ("taxis.csv",),
    "bothscore": tuple(f"epl{year}.csv" for year in range(2012, 2020)),
}
TASKS = tuple(FILES)
FIELD_GROUPS = {
    "moving": tuple(range(6)) * 2,
    "calevent": (0, 1, 1, 2, 3, 2, 3, 2, 3),
    "cycling": tuple(range(30)) * 2,
    "zonedemand": tuple(range(5)) * 2 + (5, 6),
    "oiltemp": tuple(range(7)) * 2 + (7,),
    "nyctoll": (0, 1, 2, 3) + (4,)*4 + (5,)*5,
}


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _paths(task):
    return tuple(CACHE / name for name in FILES[task])


def _verify(name, path):
    h = sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024**2):
            h.update(chunk)
    _require(h.hexdigest() == SOURCES[name][1], "Source SHA-256 mismatch for " + name)


def fetch(task):
    for path in _paths(task):
        _fetch_one(path)


def _fetch_one(dest):
    name = dest.name
    if dest.exists():
        _verify(name, dest)
        return
    url = SOURCES[name][0]
    CACHE.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=CACHE, delete=False) as handle:
        temp = Path(handle.name)
    try:
        with urlopen(url, timeout=300) as src, temp.open("wb") as stream:
            while chunk := src.read(1024**2):
                stream.write(chunk)
        _verify(name, temp)
        try:
            dest.hardlink_to(temp)
        except FileExistsError:
            _verify(name, dest)
    finally:
        temp.unlink(missing_ok=True)


def _schedule(start, end, bounds, gap=0):
    """No observed history or forecast interval can straddle a role boundary."""
    keep = np.ones(len(start), dtype=bool)
    for boundary in bounds:
        keep &= (end < boundary - gap) | (start >= boundary)
    phases = np.column_stack([np.where(start >= bounds[-1], 2, start >= b) for b in bounds[:-1]])
    phases[~keep] = -1
    return phases


def _groups(groups, test, valid):
    return np.column_stack([np.where(np.isin(groups, test), 2, np.isin(groups, v)) for v in valid])


def _moving(z):
    import gzip

    with gzip.open(z.open("move.data.gz")) as file:
        a = pd.read_csv(file, header=None)
    _require(a.shape == (6129, 38) and set(a[18]) == {2, 3}, "Unexpected robot data")
    _require(a[0].ne(a[0].shift()).sum() == a[0].nunique() == 102 and
             a.groupby(0)[2].diff().dropna().gt(0).all(), "Trial order")
    # Keep only columns known to be sonar under both orders for HEADING in the docs.
    sonars = a.iloc[:, 5:11]
    x = pd.concat([sonars, sonars.groupby(a[0]).shift(3)], axis=1)
    take = x.notna().all(axis=1)
    # Replicates of the same experimental description must stay together.
    runs = np.random.default_rng([251011, 135]).permutation(np.unique(a[1]))
    role = _groups(a.loc[take, 1], runs[:7], [runs[i:i+6] for i in (7, 13, 19)])
    return x[take], a.loc[take, 18] == 3, role


def _events(z):
    a = pd.read_csv(z.open("CalIt2.data"), header=None)
    dates = pd.to_datetime(a[1]+" "+a[2], format="%m/%d/%y %H:%M:%S")
    d = a.assign(stamp=dates).pivot(index="stamp", columns=0, values=3).sort_index()
    _require(d.shape == (5040, 2) and list(d.columns) == [7, 9] and
             (np.diff(d.index) == np.timedelta64(30, "m")).all(), "Half-hour counts")
    t = d.index
    label = np.zeros(len(t), dtype=bool)
    e = pd.read_csv(z.open("CalIt2.events"), header=None)
    for date, begin, end, _ in e.itertuples(index=False, name=None):
        a, b = pd.to_datetime([date+" "+begin, date+" "+end], format="%m/%d/%y %H:%M:%S")
        label |= (t >= a) & (t < b)
    # Only observations available at the time stamped on each reading.
    x = np.column_stack([t.day_of_week, t.hour, t.minute, d, d.shift(1), d.shift(2)])
    start = np.arange(len(t))-2
    phase = _schedule(start, start+2, np.array([56, 63, 70, 84])*48, gap=48)
    return x[2:], label[2:], phase[2:]


def _tagmotion(z):
    a = pd.read_csv(z.open("ConfLongDemo_JSI.txt"), header=None)
    # Complete half-second frames. Require a single unambiguous ground truth per frame.
    a = a.assign(frame=a[2] // 5_000_000)
    by = a.groupby([0, "frame"])
    coords = a.groupby([0, "frame", 1])[[4, 5, 6]].mean().unstack()
    status = by[7].first()
    keep = (by[7].nunique() == 1) & status.isin(("walking", "sitting")) & coords.notna().all(axis=1)
    frames = coords.loc[keep]
    person = frames.index.get_level_values(0).str[0]
    _require(set(person) == set("ABCDE") and frames.shape[1] == 12, "Unrecognized tags")
    return frames, status[keep] == "walking", _groups(person, ["E"], [["B"], ["C"], ["D"]])


def _kitchen(z):
    # Hourly means from complete civil hours, next hour's first sub-meter demand.
    d = pd.read_csv(z.open("household_power_consumption.txt"), sep=";", na_values="?")
    t = pd.to_datetime(d.Date+" "+d.Time, format="%d/%m/%Y %H:%M:%S")
    _require((np.diff(t) == np.timedelta64(1, "m")).all(), "Missing minute index")
    start = int(np.flatnonzero(t.dt.minute == 0)[0])
    count = (len(d)-start)//60
    raw = d.iloc[start:start+count*60, 2:].to_numpy(dtype=float)
    a = raw.reshape(count, 60, 7).mean(axis=1)
    hours = t.iloc[start:start+count*60:60].dt
    x = np.column_stack([hours.day_of_week, hours.hour, a])[:-1]
    ix = np.arange(len(x))
    phase = _schedule(ix, ix+1, [int(count*s) for s in (.50, .58, .66, .8)], gap=24)
    ok = np.isfinite(x).all(axis=1) & np.isfinite(a[1:, 4])
    return x[ok], a[1:, 4][ok] > 0, phase[ok]


def _cycling(z):
    # Mean and SD of acceleration and angular velocity from all five IMUs.
    axes = [j for j in range(45) if j % 9 < 6]
    data, activity, who = [], [], []
    for act in (13, 14, 15, 16, 17):
        for person in range(1, 9):
            for segment in range(1, 61):
                name = f"data/a{act}/p{person}/s{segment:02}.txt"
                a = np.loadtxt(z.open(name), delimiter=",", usecols=axes)
                _require(a.shape == (125, 30), "Activity window")
                data.append(np.r_[a.mean(axis=0), a.std(axis=0)])
                activity.append(act in (15, 16))
                who.append(person)
    return data, activity, _groups(who, [7, 8], [[1, 2], [3, 4], [5, 6]])


def _zonedemand(z):
    import re
    # This worksheet has no empty cells. Verify its layout before numeric parsing.
    with ZipFile(BytesIO(z.read("Data Morocco.xlsx"))) as book:
        _require(b'<sheet name="Laayoune" sheetId="1"' in book.read("xl/workbook.xml"), "City")
        xml = book.read("xl/worksheets/sheet1.xml")
    values = np.asarray(re.findall(rb"<v>([^<>]+)</v>", xml), dtype=np.float64).reshape(-1, 6)
    _require(values.shape == (88891, 6) and np.array_equal(values[0], np.arange(6)), "Zone matrix")
    tick = np.rint(values[1:, 0] * 1440).astype(np.int64)
    load = values[1:, 1:]
    # Sample hourly in source order. Discard local clock jumps, even inside the horizon.
    i = np.arange(6, len(load)-6, 6)
    i = i[(np.lib.stride_tricks.sliding_window_view(np.diff(tick), 12)[i-6] == 10).all(axis=1)]
    x = np.column_stack([load[i], load[i-6], (tick[i] // 60) % 24, (tick[i] // 1440 - 2) % 7])
    y = load[i+6].sum(axis=1) > load[i].sum(axis=1)
    phase = _schedule(i-6, i+6, [45000, 51000, 57000, 71000], gap=144)
    return x, y, phase


def _oiltemp(path):
    d = pd.read_csv(path)
    t = pd.to_datetime(d.pop("date"))
    _require(d.shape == (17420, 7) and (np.diff(t) == np.timedelta64(1, "h")).all(),
             "ETTh1 chronology")
    i = np.arange(24, 20*720-6)
    x = np.column_stack([d.to_numpy()[i], d.to_numpy()[i-24], t.dt.hour.iloc[i]])
    temp = d.OT.to_numpy()
    # Nominal 30-day months as in the 12/4/4-month ETT benchmark, final four months held out.
    return x, temp[i+6] > temp[i], _schedule(i-24, i+6, np.array([10, 11, 12, 16])*720, gap=24)


def _nyctoll(path):
    d = pd.read_csv(path)
    t = pd.to_datetime(d.pickup)
    end = pd.to_datetime(d.dropoff)
    start = pd.Timestamp("2019-03-01")
    stop = pd.Timestamp("2019-04-01")
    areas = ("Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island")
    # Origin and destination boroughs assumed known. No fare, distance or elapsed time.
    counts = d.passengers.between(1, 6)
    ok = counts & (t >= start) & (end < stop) & (end > t) & ~t.duplicated(keep=False)
    ok &= d.pickup_borough.isin(areas) & d.dropoff_borough.isin(areas) & d.tolls.ge(0)
    x = np.column_stack([t.dt.day_of_week, t.dt.hour*60 + t.dt.minute,
                         d.passengers, d.color == "yellow",
                         *[d.pickup_borough == b for b in areas[:-1]],
                         *[d.dropoff_borough == b for b in areas]])
    bounds = pd.to_datetime(["2019-03-14", "2019-03-17", "2019-03-20", "2019-03-25"])
    phase = _schedule(t, end, bounds, gap=pd.Timedelta(hours=6))
    return x[ok], d.tolls[ok] > 0, phase[ok]


def _bothscore(paths):
    # Season-local histories only. No observation from today's fixtures, even for later games.
    out, labels, seasons = [], [], []
    months = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
    for year, path in zip(range(2012, 2020), paths, strict=True):
        d = pd.read_csv(path)
        fields = d.Date.str.split(expand=True)
        dates = pd.to_datetime(dict(year=fields[3], month=fields[1].map(
            {m: j+1 for j, m in enumerate(months)}), day=fields[2]))
        scores = d.FT.str.extract(r"^(\d+)[-–](\d+)$").astype(int)
        d = d.assign(when=dates, hg=scores[0], ag=scores[1])
        _require(len(d) == 380 and d["Team 1"].nunique() == 20 and
                 d.when.dt.year.isin([year, year+1]).all() and
                 not d.duplicated(["Team 1", "Team 2"]).any(), "Premier League season")
        history = {}
        for _, matches in d.groupby("when", sort=True):
            games = list(matches[["Team 1", "Team 2", "hg", "ag"]].itertuples(index=False, name=None))
            for home, away, u, v in games:
                if min(len(history.get(s, [])) for s in (home, away)) < 5:
                    continue
                row = []
                for team in (home, away):
                    a, b = np.array(history[team]).T
                    row.extend([a.sum(), b.sum(), (a > 0).sum(), (b == 0).sum(),
                                a[-5:].sum(), b[-5:].sum(), (a[-5:] > b[-5:]).sum(), len(a)])
                out.append(row)
                labels.append(u > 0 and v > 0)
                seasons.append(year)
            for home, away, u, v in games:
                history.setdefault(home, []).append((u, v))
                history.setdefault(away, []).append((v, u))
        _require(all(len(a) == 38 for a in history.values()), "Fixture totals")
    return out, labels, _schedule(np.array(seasons), np.array(seasons), [2015, 2016, 2017, 2018])


_READ = {
    "moving": _moving, "calevent": _events, "tagmotion": _tagmotion, "kitchen": _kitchen,
    "cycling": _cycling, "zonedemand": _zonedemand, "oiltemp": _oiltemp,
    "nyctoll": _nyctoll, "bothscore": _bothscore,
}


def _finish(task, x, y, phase):
    valid = (phase >= 0).all(axis=1)
    x = np.array(np.asarray(x)[valid], dtype=np.float64, order="C", copy=True)
    y = np.asarray(y)[valid].astype(np.int64)
    phase = phase[valid].astype(np.int64)
    x[x == 0.] = 0.
    z = x.astype(np.float32)
    _require(x.ndim == 2 and 4 <= x.shape[1] <= 64 and np.isfinite(z).all() and
             phase.shape == (len(x), 3) and np.isin(phase, [0, 1, 2]).all(), "Design error")
    z[z == 0.] = 0.
    profiles = z.view(f"V{z.strides[0]}").ravel()
    # A shared profile survives only in its highest-priority role triple.
    _, ids = np.unique(profiles, return_inverse=True)
    rank = phase @ np.array([9, 3, 1])
    top = np.full(ids.max()+1, -1, dtype=np.int64)
    np.maximum.at(top, ids, rank)
    keep = np.flatnonzero(top[ids] == rank)
    order = np.random.default_rng([251011, TASKS.index(task)]).permutation(keep)
    return x[order], y[order], phase[order]


@lru_cache(maxsize=1)
def _load_once(task, paths):
    if paths[0].suffix == ".zip":
        with ZipFile(paths[0]) as z:
            return _finish(task, *_READ[task](z))
    return _finish(task, *_READ[task](paths[0] if len(paths) == 1 else paths))


def load(task, replication=0):
    """Fixed test across three internal validation partitions."""
    if task not in TASKS:
        raise ValueError("Unknown 251 study task")
    if type(replication) is not int or replication not in (0, 1, 2):
        raise ValueError("Expected replication 0, 1 or 2")
    paths = _paths(task)
    for path in paths:
        _verify(path.name, path)
    x, y, phase = _load_once(task, paths)
    parts = tuple(np.flatnonzero(phase[:, replication] == j).astype(np.int64) for j in range(3))
    _require(all(len(p) >= 100 and set(y[p]) == {0, 1} for p in parts), "Degenerate partition")
    return x.copy(), y.copy(), *parts


def digest(*arrays):
    checksum = sha256()
    for a in arrays:
        checksum.update(str((a.shape, a.dtype.str)).encode("ascii"))
        checksum.update(np.ascontiguousarray(a).view("u1"))
    return checksum.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Download missing files and verify SHA-256")
    args = parser.parse_args()
    for task in TASKS:
        if args.fetch:
            fetch(task)
        for rep in range(3):
            x, y, *parts = load(task, rep)
            print(task, rep, x.shape, [(len(p), int(y[p].sum())) for p in parts],
                  digest(x, y, *parts), flush=True)


if __name__ == "__main__":
    main()
