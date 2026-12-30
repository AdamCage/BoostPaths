"""Nine UCI sources for the independent panel of study 248. Network only on --fetch."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd


CACHE = Path(__file__).resolve().parents[2] / "outputs/pooled248/uci"
SOURCES = {
    "smlhouse": (274, "sml2010",
                  "c270da7bca968dba4c117c3580b56d49a5031afea5cbf483951aa21f174545fa"),
    "lamp": (374, "appliances+energy+prediction",
                  "2fccf354445d886e7917620b0195db1f3e3e34d5a067a93b844694a4c561255a"),
    "steeluse": (851, "steel+industry+energy+consumption",
                  "d82d28b33780ff1582507fcf08ae764ff648af459d58234370c551e62aadeaef"),
    "microgen": (994, "micro+gas+turbine+electrical+energy+prediction",
                  "9a5b3fa76e24076c914b73378467539a550641e280015f5e2e88510b493f530f"),
    "aremmove": (366, "activity+recognition+system+based+on+multisensor+data+fusion+arem",
                  "a328bd9f4a4017546c2359b371c1a820441e9e83346922fde3c3b058c7209000"),
    "ujifloor": (310, "ujiindoorloc",
                  "893512b82dfd7a7c345d84195b1c8019fbca0fa0d7820ce491ce5aa45ec3782f"),
    "blogreply": (304, "blogfeedback",
                  "1ba74e5ad920f7cd037502b2968581cc695146a226a73eff52fe8ad875ed4bcf"),
    "newslink": (432, "news+popularity+in+multiple+social+media+platforms",
                  "5b8a7a10c8942a611da33d0fd4df7cb100f9f1b47d49a73fd13b142624f66f81"),
    "thaivideo": (488, "facebook+live+sellers+in+thailand",
                  "b8166d06d0376775a026eeee1a929836948bd4e7f84c03f3b1b08a0543df97b1"),
}
TASKS = tuple(SOURCES)
FIELD_GROUPS = {"newslink": (0, 1, 0, 1, 2, 3, 4, 4, 4, 4)}


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _path(task):
    return CACHE / f"{SOURCES[task][0]}.zip"


def _verify(task, path):
    h = sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024**2):
            h.update(chunk)
    _require(h.hexdigest() == SOURCES[task][2], "Source SHA-256 mismatch for " + task)


def fetch(task):
    dest = _path(task)
    if dest.exists():
        _verify(task, dest)
        return
    code, slug, _ = SOURCES[task]
    url = f"https://archive.ics.uci.edu/static/public/{code}/{slug}.zip"
    CACHE.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=CACHE, delete=False) as handle:
        temp = Path(handle.name)
    try:
        with urlopen(url, timeout=300) as src, temp.open("wb") as stream:
            while chunk := src.read(1024**2):
                stream.write(chunk)
        _verify(task, temp)
        try:
            dest.hardlink_to(temp)
        except FileExistsError:
            _verify(task, dest)
    finally:
        temp.unlink(missing_ok=True)


def _time(start, stop, cuts, test, gap="0s"):
    """Keep the same examples in all replicates, with embargoes at every cut."""
    a, b = pd.DatetimeIndex(start), pd.DatetimeIndex(stop)
    _require((b >= a).all() and len(cuts) == 3, "Invalid horizon")
    valid = np.ones(len(a), dtype=bool)
    for t in pd.to_datetime([*cuts, test], format="mixed"):
        valid &= (b < t - pd.Timedelta(gap)) | (a >= t)
    phases = np.column_stack([np.where(a >= pd.Timestamp(test), 2, a >= pd.Timestamp(c))
                              for c in cuts])
    phases[~valid] = -1
    return phases


def _hour(d, stamp, fields, response, cuts, test, positive=False):
    """Use only the current sensor row and a target exactly one hour later."""
    stamp = pd.DatetimeIndex(stamp)
    _require(stamp.is_unique and stamp.is_monotonic_increasing, "Unordered sensor records")
    dest = stamp.get_indexer(stamp + pd.Timedelta(hours=1))
    i = np.flatnonzero(dest >= 0)
    j = dest[i]
    phase = _time(stamp[i], stamp[j], cuts, test, gap="1h")
    value = d[response].to_numpy()
    x = np.column_stack((d.loc[:, fields].to_numpy()[i], stamp[i].day_of_week,
                         stamp[i].hour, stamp[i].minute))
    return x, value[j] > (0 if positive else value[i]), phase


def _sml(z):
    d = pd.concat([pd.read_csv(z.open(f"NEW-DATA-{i}.T15.txt"), sep=r"\s+",
                               skiprows=1, header=None) for i in (1, 2)], ignore_index=True)
    time = pd.to_datetime(d[0]+" "+d[1], format="%d/%m/%Y %H:%M")
    # Skip weather forecast, three invariant switches and provided weekday.
    return _hour(d, time, [2, 3, *range(5, 18), 21, 22], 2,
                 ("2012-03-30", "2012-04-01", "2012-04-03"), "2012-04-18")


def _lamp(z):
    d = pd.read_csv(z.open("energydata_complete.csv"))
    # Drop interpolated airport weather and random controls.
    _require(d.columns[20] == "RH_9", "Unexpected Belgian sensor fields")
    return _hour(d, pd.to_datetime(d.date), d.columns[1:21], "lights",
                 ("2016-03-25", "2016-04-01", "2016-04-08"), "2016-05-01", positive=True)


def _steel(z):
    d = pd.read_csv(z.open("Steel_industry_data.csv"))
    time = pd.to_datetime(d.date, format="%d/%m/%Y %H:%M")
    # Midnight is listed as the last slot of the preceding operation day.
    time += pd.to_timedelta(d.NSM.eq(0).astype(int), unit="D")
    _require(time.diff().iloc[1:].eq(pd.Timedelta(minutes=15)).all(), "Steel clock drift")
    return _hour(d, time, d.columns[[1, 2, 3, 5, 6]], "Usage_kWh",
                 ("2018-07-01", "2018-08-01", "2018-09-01"), "2018-10-01")


def _stack(parts):
    return tuple(np.concatenate(v, axis=0) for v in zip(*parts, strict=True))


def _micro(z):
    # Outer split by experiment as distributed. Three two-experiment validation sets.
    trials = {"train": (1, 9, 20, 21, 23, 24), "test": (4, 22)}
    out = []
    for split, numbers in trials.items():
        with ZipFile(BytesIO(z.read(f"{split}.zip"))) as archive:
            for n in numbers:
                d = pd.read_csv(archive.open(f"{split}/ex_{n}.csv"))
                seconds = d.time.to_numpy()
                _require((np.diff(seconds) > 0).all(), "Invalid time within experiment")
                # One example every five recorded samples. History never crosses trials.
                i = np.arange(60, len(d), 5)
                j = np.searchsorted(seconds, seconds[i]+60)
                i = i[j < len(d)]
                j = j[:len(i)]
                points = i[:, None] - np.array([0, 5, 15, 30, 60])
                x = d[["input_voltage", "el_power"]].to_numpy()[points].reshape(len(i), -1)
                y = d.el_power.to_numpy()[j] > 3000
                role = [2 if split == "test" else int(n in val)
                        for val in ((1, 20), (9, 21), (23, 24))]
                out.append((x, y, np.tile(role, (len(i), 1))))
    return _stack(out)


def _arem(z):
    out, seen = [], set()
    files = [name for name in z.namelist() if name.endswith(".csv")]
    _require(len(files) == 88, "Unexpected AReM recordings")
    for name in sorted(files, key=lambda s: (len(s), s)):
        category, tail = name.split("/")
        index = int(tail.removeprefix("dataset").removesuffix(".csv"))
        raw = z.read(name).replace(b",", b" ")  # includes one whitespace-delimited file
        a = np.loadtxt(BytesIO(raw), skiprows=5)
        _require(a.shape in ((480, 7), (479, 7)) and (np.diff(a[:, 0]) > 0).all(),
                 "Invalid activity sequence")
        # Repeated files include a recording with different multiplicities.
        key = sha256(np.unique(a[:, 1:], axis=0).tobytes()).digest()
        if key in seen:
            continue
        seen.add(key)
        y = category in ("walking", "cycling", "bending1", "bending2")
        # A repetition number is kept together even across different activities.
        fold = (index-1) % 5
        role = [2 if fold == 4 else int(fold == j) for j in range(3)]
        out.append((a[:, 1:], np.full(len(a), y), np.tile(role, (len(a), 1))))
    _require(len(out) == 81, "Unexpected distinct AReM recordings")
    return _stack(out)


def _uji(z):
    dev, test = [pd.read_csv(z.open(f"UJIndoorLoc/{part}Data.csv"))
                 for part in ("training", "validation")]
    _require(dev.TIMESTAMP.max() < test.TIMESTAMP.min() and test.USERID.eq(0).all()
             and dev.USERID.gt(0).all(), "Changed localization blocks")
    d = pd.concat([dev, test], ignore_index=True)
    # Use all beacons without choosing them from evaluation frequencies.
    signals = d.iloc[:, :520].to_numpy(dtype=np.int64, copy=True)
    _require(d.columns[519] == "WAP520" and np.all((signals == 100) |
             ((signals >= -104) & (signals <= 0))), "Unexpected beacon values")
    signals[signals == 100] = -105
    x = signals.reshape(len(d), 52, 10).max(axis=2)
    user = d.USERID.to_numpy()
    # Allocate whole users to five folds by decreasing sample count, lightest first.
    sizes = dev.USERID.value_counts()
    counts = np.zeros(5, dtype=np.int64)
    fold = np.full(len(user), -1, dtype=np.int64)
    for uid in sorted(sizes.index, key=lambda uid: (-sizes[uid], uid)):
        batch = np.argmin(counts)
        fold[user == uid] = batch
        counts[batch] += sizes[uid]
    phase = np.column_stack([np.where(user == 0, 2, fold == j) for j in range(3)])
    return x, d.FLOOR.eq(0), phase


def _blog(z):
    # Current post only. Skip site-wide and parent aggregates and all text features.
    columns = [50, 51, 52, 53, 55, 56, 57, 58, 60, 61, *range(262, 276), 280]
    out = []
    for name in sorted(z.namelist()):
        d = pd.read_csv(z.open(name), header=None, usecols=columns)
        if name == "blogData_train.csv":
            # 2010-2011, individual base dates not provided.
            phase = np.zeros((len(d), 3), dtype=np.int64)
        else:
            t = pd.to_datetime(name, format="blogData_test-%Y.%m.%d.%H_%M.csv")
            # Keep base dates more than 96 h apart across roles since
            # 72 hours of post history precede a 24-hour response.
            phase = _time([t], [t + pd.Timedelta(hours=96)],
                          ("2012-02-06", "2012-02-13", "2012-02-20"), "2012-03-01")
            phase = np.repeat(phase, len(d), axis=0)
        week = d[list(range(262, 276))].to_numpy().reshape(len(d), 2, 7)
        _require(np.isin(week, [0, 1]).all() and (week.sum(axis=2) == 1).all(),
                 "Invalid weekday indicators")
        x = np.column_stack((d[columns[:10]], week.argmax(axis=2)))
        out.append((x, d[280].gt(0).to_numpy(), phase))
    return _stack(out)


def _news(z):
    d = pd.read_csv(z.open("Data/News_Final.csv"))
    title = d.Title.str.lower().str.replace(r"\W+", "", regex=True)
    # Keep one occurrence per normalized title, dropping ambiguous IDs entirely.
    d = d.assign(key=title).loc[~d.IDLink.duplicated(keep=False) & title.str.len().gt(0)]
    d = d.sort_values(["PublishDate", "IDLink"]).drop_duplicates("key", keep="first")
    d = d.dropna(subset=["Headline", "SentimentTitle", "SentimentHeadline"])
    summary = d.Headline.str.lower().str.replace(r"\W+", "", regex=True)
    d = d.loc[summary.str.len().gt(0) & ~summary.duplicated(keep="first")]
    d = d.loc[d.LinkedIn.ge(0) & d.PublishDate.ge("2015-11-01") & d.PublishDate.lt("2016-07-01")]
    time = pd.to_datetime(d.PublishDate)
    phase = _time(time, time+pd.Timedelta(days=2),
                  ("2016-03-01", "2016-03-15", "2016-04-01"), "2016-05-01")
    topics = ("economy", "microsoft", "obama", "palestine")
    _require(d.Topic.isin(topics).all(), "Unexpected news topics")
    x = np.column_stack((d.SentimentTitle, d.SentimentHeadline, d.Title.str.len(),
                         d.Headline.str.len(), time.dt.day_of_week, time.dt.hour,
                         *(d.Topic.eq(topic) for topic in topics)))
    return x, d.LinkedIn.gt(0), phase


def _thai(z):
    d = pd.read_csv(z.open("Live_20210128.csv"))
    # Retrospective format recognition. No claim of forecasting these responses.
    d = d.loc[d.status_type.isin(["photo", "video"])]
    d = d.drop_duplicates(subset=list(d.columns[1:12]))
    time = pd.to_datetime(d.status_published, format="%m/%d/%Y %H:%M")
    phase = _time(time, time, ("2016-07-01", "2017-01-01", "2017-07-01"), "2018-01-01")
    # Omit total reactions, which can duplicate a sum of the subcounts.
    x = np.column_stack((d.iloc[:, 4:12], time.dt.day_of_week, time.dt.hour))
    return x, d.status_type.eq("video"), phase


_READ = {"smlhouse": _sml, "lamp": _lamp, "steeluse": _steel, "microgen": _micro,
         "aremmove": _arem, "ujifloor": _uji, "blogreply": _blog,
         "newslink": _news, "thaivideo": _thai}


def _finish(task, x, y, phase):
    valid = (phase >= 0).all(axis=1)
    x = np.array(np.asarray(x)[valid], dtype=np.float64, order="C", copy=True)
    y = np.asarray(y)[valid].astype(np.int64)
    phase = phase[valid].astype(np.int64)
    x[x == 0.] = 0.
    z = x.astype(np.float32)
    _require(x.ndim == 2 and 5 <= x.shape[1] <= 64 and np.isfinite(z).all() and
             phase.shape == (len(x), 3) and np.isin(phase, [0, 1, 2]).all(), "Design error")
    z[z == 0.] = 0.
    profiles = z.view(f"V{z.strides[0]}").ravel()
    # A shared profile survives only in its highest-priority role triple.
    _, ids = np.unique(profiles, return_inverse=True)
    rank = phase @ np.array([9, 3, 1])
    top = np.full(ids.max()+1, -1, dtype=np.int64)
    np.maximum.at(top, ids, rank)
    keep = np.flatnonzero(top[ids] == rank)
    order = np.random.default_rng([248012, SOURCES[task][0]]).permutation(keep)
    return x[order], y[order], phase[order]


def load(task, replication=0):
    """Rows are fixed across repetitions. Only train/validation membership changes."""
    if task not in TASKS:
        raise ValueError("Unknown 248 UCI task")
    if type(replication) is not int or replication not in (0, 1, 2):
        raise ValueError("Expected replication 0, 1 or 2")
    path = _path(task)
    _verify(task, path)
    with ZipFile(path) as archive:
        x, y, phase = _finish(task, *_READ[task](archive))
    parts = tuple(np.flatnonzero(phase[:, replication] == j).astype(np.int64) for j in range(3))
    _require(all(len(p) >= 100 and set(y[p]) == {0, 1} for p in parts), "Degenerate partition")
    return x, y, *parts


def digest(*arrays):
    checksum = sha256()
    for a in arrays:
        checksum.update(str((a.shape, a.dtype.str)).encode("ascii"))
        checksum.update(np.ascontiguousarray(a).view("u1"))
    return checksum.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Download missing archives from UCI")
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
