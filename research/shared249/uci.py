"""Nine UCI sources for the independent panel of study 249. Network only on --fetch."""

import argparse
import re
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd


CACHE = Path(__file__).resolve().parents[2] / "outputs/shared249/uci"
SOURCES = {
    "gasstim": (362, "gas+sensors+for+home+activity+monitoring",
                  "7c143b9f4402a8205ebe8072c2ce0967c25741f1865e23d650e981053294f395"),
    "stadium": (157, "dodgers+loop+sensor",
                  "5fe4c4feabf9e66b03736c746871040d38b3d07865271e85d463ed38113a46b4"),
    "penupper": (177, "uji+pen+characters+version+2",
                  "0881b522911b99d9922820289441b50fd3d307f71cd7f9cc70e86872424a5f90"),
    "scitos": (194, "wall+following+robot+navigation+data",
                  "7c1a3838be678585570fa7fa675217ee626b3aa277bb187dde627418b5e95ed2"),
    "arabiczero": (195, "spoken+arabic+digit",
                  "3c8c83404289c49631605421830872be337d92d887e61798385aacbe9423010d"),
    "gestrest": (302, "gesture+phase+segmentation",
                  "58e7259cf700fa5001ade8983bea853508c529ede030e97e76decb9952352693"),
    "cargodelay": (382, "cargo+2000+freight+tracking+and+tracing",
                  "6f21dcb4d3973a9a2daa651dba66e788764927da17c5bd452236f814d9f489e2"),
    "weeksale": (396, "sales+transactions+dataset+weekly",
                  "dededa20f199af8f2bb96184bb1696befda902849a700bde283fe763afc90ba9"),
    "valve": (447, "condition+monitoring+of+hydraulic+systems",
                  "24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2"),
}
TASKS = tuple(SOURCES)
FIELD_GROUPS = {
    "arabiczero": tuple(range(13)) * 3,
    "valve": tuple(range(7)) * 2,
}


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



def _stack(parts):
    return tuple(np.concatenate(v, axis=0) for v in zip(*parts, strict=True))


def _groups(key, code):
    """Shuffle whole groups independently of labels. Reserve fold zero for testing."""
    _, index = np.unique(key, axis=0, return_inverse=True)
    order = np.random.default_rng([249011, code]).permutation(index.max() + 1)
    folds = order[index] % 5
    return np.column_stack([np.where(folds == 0, 2, folds == j) for j in (1, 2, 3)])


def _gasstim(archive):
    meta = pd.read_csv(archive.open("HT_Sensor_metadata.dat"), sep=r"\s+")
    with ZipFile(BytesIO(archive.read("HT_Sensor_dataset.zip"))) as data:
        raw = pd.read_csv(data.open("HT_Sensor_dataset.dat"), sep=r"\s+")
    d = raw.drop_duplicates(["id", "time"], keep=False).merge(meta, on="id", validate="m:1")
    d = d.loc[d["class"].isin(["wine", "banana"]) & (d.time >= 1/60) & (d.time < d.dt - 1/60)]
    day = pd.to_datetime(d.date, format="%m-%d-%y")
    end = day + pd.to_timedelta(d.t0 + d.dt, unit="h")
    phase = _time(day, end.groupby(day).transform("max"),
                  ("2015-08-03", "2015-08-10", "2015-08-17"), "2015-08-24", gap="3h")
    return d[[f"R{i}" for i in range(1, 9)] + ["Temp.", "Humidity"]], d["class"].eq("wine"), phase


def _stadium(archive):
    d = pd.read_csv(archive.open("Dodgers.data"), header=None)
    e = pd.read_csv(archive.open("Dodgers.events"), header=None, encoding="latin-1")
    ends = np.sort(pd.to_datetime(e[0] + " " + e[2], format="%m/%d/%y %H:%M:%S").to_numpy())
    stamp = pd.DatetimeIndex(pd.to_datetime(d[0], format="%m/%d/%Y %H:%M"))
    _require((np.diff(stamp) == np.timedelta64(5, "m")).all(), "Irregular sample period")
    times = np.arange(6, len(d), 2)
    counts = d[1].to_numpy()[times[:, None] - np.arange(7)]
    ok = counts.min(axis=1) >= 0
    now = stamp[times[ok]]
    latest = np.searchsorted(ends, now, side="right") - 1
    y = (latest >= 0) & ((now - ends[latest]) < pd.Timedelta("1h"))
    x = np.column_stack([counts[ok], now.day_of_week, 60 * now.hour + now.minute])
    phase = _time(now - pd.Timedelta("1h"), now,
                  ("2005-07-01", "2005-07-15", "2005-08-01"), "2005-09-01")
    return x, y, phase


def _penupper(archive):
    records = iter(archive.read("ujipenchars2.txt").decode().splitlines())
    x, y, phase = [], [], []
    for line in records:
        if not line.startswith("WORD "):
            continue
        _, char, session = line.split()
        n = int(next(records).split()[1])
        strokes = [np.array(next(records).split()[3:], dtype=np.int64).reshape(-1, 2)
                   for _ in range(n)]
        if not (char.isascii() and char.isalpha()):
            continue
        xy = np.concatenate(strokes)
        w, h = np.ptp(xy, axis=0)
        scale = max(w, h, 1)
        u = (xy - xy.min(axis=0)) / scale
        movement = sum(np.abs(np.diff(s, axis=0)).sum() for s in strokes) / scale
        x.append([n, len(xy), w / max(w + h, 1), *u[0], *u[-1],
                  *u.mean(axis=0), *u.std(axis=0), movement])
        y.append(char.isupper())
        writer = int(session.split("_W")[1].split("-")[0])
        phase.append([2 if session.startswith("tst_") else int(writer % 5 == j) for j in range(3)])
    _require(len(x) == 60 * 2 * 52, "Unexpected number of letters")
    return x, y, np.array(phase)


def _scitos(archive):
    d = pd.read_csv(archive.open("sensor_readings_24.data"), header=None)
    advance = 9
    step = np.arange(len(d) - advance)
    eligible = np.ones(len(step), dtype=bool)
    for boundary in (2800, 3200, 3600, 4300):
        eligible &= (step + advance < boundary - 90) | (step >= boundary)
    phase = np.column_stack([np.where(step >= 4300, 2, step >= v) for v in (2800, 3200, 3600)])
    phase[~eligible] = -1
    return d.iloc[:-advance, :24], d.iloc[advance:, 24].eq("Move-Forward"), phase


def _arabiczero(archive):
    parts = []
    for tag, size in (("Train", 660), ("Test", 220)):
        data = archive.read(tag + "_Arabic_Digit.txt").strip()
        blocks = re.split(rb"\n\s*\n", data)
        _require(len(blocks) == 10 * size, "Unexpected speech layout")
        x = []
        for b in blocks:
            coeff = np.fromstring(b, sep=" ").reshape(-1, 13)
            x.append([*coeff.mean(axis=0), *coeff.std(axis=0), *np.ptp(coeff, axis=0)])
        i = np.arange(len(x))
        bundle = (i % size) // 10
        phase = np.column_stack([(bundle % 5 == j).astype(int) for j in range(3)])
        if tag == "Test":
            phase[:] = 2
        # Recover positions in the official file before removing exact repeats.
        first = np.flatnonzero(~pd.Series(blocks).duplicated())
        parts.append((np.array(x)[first], (i < size)[first], phase[first]))
    return _stack(parts)


def _gestrest(archive):
    parts = []
    for clip in ("a1", "a2", "a3", "b1", "b3", "c1", "c3"):
        d = pd.read_csv(archive.open(clip + "_raw.csv"), encoding="latin-1")
        group = [2, 2, 2] if clip[0] == "c" else [clip[0] == "a", clip[0] == "b", clip[1] == "3"]
        parts.append((d.iloc[:, :18], d.phase.eq("Rest"), np.tile(group, (len(d), 1))))
    return _stack(parts)


def _cargodelay(archive):
    d = pd.read_csv(archive.open("c2k_data_comma.csv"), na_values="?").dropna(subset=["nr"])
    planned = [leg + field for leg in ("i1_", "o_")
               for field in ("rcs_p", "dep_1_p", "rcf_1_p", "dlv_p", "hops")]
    _require(d.nr.is_unique and d.o_dlv_e.notna().all(), "Unexpected shipment identifiers")
    return d[planned + ["legs"]], d.o_dlv_e > d.o_dlv_p, _groups(d.o_dep_1_place.to_numpy(), 382)


def _weeksale(archive):
    d = pd.read_csv(archive.open("Sales_Transactions_Dataset_Weekly.csv"))
    raw = d[[f"W{i}" for i in range(52)]].to_numpy()
    product, week = np.indices((len(d), 46)).reshape(2, -1)
    week += 6
    past = raw[product[:, None], week[:, None] - np.arange(1, 7)]
    phase = np.column_stack([np.where(week >= 40, 2, week >= c) for c in (16, 24, 32)])
    for c in (16, 24, 32, 40):
        phase[(week >= c) & (week < c + 6)] = -1
    return np.column_stack([past, week]), raw[product, week] > 0, phase


def _valve(archive):
    p = pd.read_csv(archive.open("profile.txt"), sep=r"\s+", header=None)
    means, sds = [], []
    for name in ("PS1", "FS1", "FS2", "TS1", "TS2", "TS3", "TS4"):
        columns = range(0, 6000, 10) if name == "PS1" else None
        series = pd.read_csv(archive.open(name + ".txt"), sep="\t", header=None,
                             usecols=columns).to_numpy()
        means.append(series.mean(axis=1))
        sds.append(series.std(axis=1))
    return np.column_stack(means + sds), p[1] < 100, _groups(p[[0, 2, 3]].to_numpy(), 447)


_READ = {
    "gasstim": _gasstim, "stadium": _stadium, "penupper": _penupper,
    "scitos": _scitos, "arabiczero": _arabiczero, "gestrest": _gestrest,
    "cargodelay": _cargodelay, "weeksale": _weeksale, "valve": _valve,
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
    order = np.random.default_rng([249012, SOURCES[task][0]]).permutation(keep)
    return x[order], y[order], phase[order]


def load(task, replication=0):
    """Rows are fixed across repetitions. Only train/validation membership changes."""
    if task not in TASKS:
        raise ValueError("Unknown 249 UCI task")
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
