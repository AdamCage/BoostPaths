"""UCI tasks for 247. Only --fetch accesses the network."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pandas as pd


CACHE = Path(__file__).resolve().parents[2] / "outputs/guarded247/uci"
SOURCES = {
    "anuran": (406, "anuran+calls+mfccs",
               "f440702d581b8d7edf2cd7ed336abe3211fc686792eef3b2665a6f3008bbbc81"),
    "avila": (459, "avila",
              "6a7e552eb45f8766a4207a6407fcff98d25ac5482759f2ca84a871dd9f5ca202"),
    "seoulbias": (514, "bias+correction+of+numerical+prediction+model+temperature+forecast",
                  "822659f0ed1e778c331a1f0b1db2bd21745ee476153fa93ef9c8e1b720938bb6"),
    "brumpark": (482, "parking+birmingham",
                 "af7d1b1b5bb85aa6cbf0e5212d06e76470a7fbe6c42c86ea01bf4c36d3a56ad8"),
    "tetouan": (849, "power+consumption+of+tetouan+city",
                "3c4bf684161180937043a9fb65701a83d44b740b0d42f0492b6e7aec57ddbbfe"),
    "cobot": (963, "ur3+cobotops",
              "233334eeb5370e594ea621796ca2d693bd4980cc2bb24fa749b1b633a4993c8d"),
    "roomcount": (864, "room+occupancy+estimation",
                  "a0db79ee96ea297c22458ac77a28fba20d41246e75d24b2655ca3ab624cc08fd"),
    "wifiloc": (422, "wireless+indoor+localization",
                "afb3e4f3674409642e6606e14faf4cb66edc3a8c74034839f1cee4e017c59a4e"),
    "glove": (391, "mocap+hand+postures",
              "8b4f1f6c115831b6dbf0f0e1d0ab97c1c17cb446dd2ad49301752a9576b5bbb7"),
}
TASKS = tuple(SOURCES)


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


def _grouped(groups, code):
    """Fixed fifth (fold 4) for testing. Rotate three other validation folds."""
    distinct, idx = np.unique(groups, return_inverse=True)
    assignment = np.random.default_rng([247011, code]).permutation(len(distinct)) % 5
    fold = assignment[idx]
    return np.column_stack([np.where(fold == 4, 2, fold == r) for r in range(3)])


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


def _anuran(z):
    d = pd.read_csv(z.open("Frogs_MFCCs.csv"))
    _require(d.RecordID.nunique() == 60 and d.shape == (7195, 26), "Unexpected recordings")
    return d.iloc[:, :22].to_numpy(), d.Family.eq("Leptodactylidae"), _grouped(d.RecordID, 406)


def _avila(z):
    # The published train and test share almost all page-layout signatures.
    d = pd.concat([pd.read_csv(z.open(f"avila/avila-{file}.txt"), header=None)
                   for file in ("tr", "ts")], ignore_index=True)
    page = d.groupby([0, 1, 2], sort=True).ngroup()
    _require(len(d) == 20867 and d.groupby(page)[[3, 4]].nunique().max().max() == 1,
             "Unexpected page layouts")
    return d.iloc[:, 5:10].to_numpy(), d[10].eq("A"), _grouped(page, 459)


def _seoul(z):
    d = pd.read_csv(z.open("Bias_correction_ucl.csv"))
    # Exclude two undated dataset-level extrema and avoid future observed features.
    fields = list(d.columns[2:22])
    _require(fields[-1] == "Slope" and d.Date.isna().sum() == 2, "Unexpected Seoul schema")
    d = d.dropna(subset=["Date", "Next_Tmax", *fields])
    day = pd.to_datetime(d.Date)
    phase = _time(day, day + pd.Timedelta(days=1),
                  ("2016-06-30", "2016-07-10", "2016-07-20"), "2017-06-30")
    return d[fields].to_numpy(), d.Next_Tmax > d.LDAPS_Tmax_lapse, phase


def _parking(z):
    d = pd.read_csv(z.open("dataset.csv"))
    observed = pd.to_datetime(d.LastUpdated)
    slot = observed.dt.round("30min")
    d = d.assign(slot=slot, stamp=observed)
    unique = ~d.duplicated(["SystemCodeNumber", "slot"], keep=False)
    keep = unique & ((observed - slot).abs() <= pd.Timedelta(minutes=5))
    d = d.loc[keep & d.Occupancy.between(0, d.Capacity) & d.Capacity.gt(0)].copy()
    d["later"] = d.slot + pd.Timedelta(hours=1)
    w = d.merge(d, left_on=["SystemCodeNumber", "later"], right_on=["SystemCodeNumber", "slot"],
                validate="one_to_one", suffixes=("", "_next"))
    _require(w.Capacity.eq(w.Capacity_next).all(), "Capacity changed during horizon")
    phase = _time(w.stamp, w.stamp_next, ("2016-11-16", "2016-11-19", "2016-11-22"), "2016-12-01")
    x = np.column_stack((w.Capacity, w.Occupancy, w.Occupancy / w.Capacity,
                         w.slot.dt.day_of_week, w.slot.dt.hour, w.slot.dt.minute,
                         w.slot.dt.day_of_year))
    return x, w.Occupancy_next > w.Occupancy, phase


def _tetouan(z):
    d = pd.read_csv(z.open("Tetuan City power consumption.csv"))
    time = pd.to_datetime(d.DateTime, format="%m/%d/%Y %H:%M")
    _require(time.diff().iloc[1:].eq(pd.Timedelta(minutes=10)).all(), "Irregular power samples")
    h = 144  # exactly one day
    now = time.iloc[:-h]
    phase = _time(now, time.iloc[h:], ("2017-07-01", "2017-07-15", "2017-08-01"), "2017-10-01")
    x = np.column_stack((d.iloc[:-h, 1:9], now.dt.month, now.dt.day_of_week, now.dt.hour, now.dt.minute))
    zone = d["Zone 1 Power Consumption"].to_numpy()
    return x, zone[h:] > zone[:-h], phase


def _robot_frame(z):
    # Sparse Excel worksheet. Index by cell address to retain genuinely missing cells.
    with ZipFile(BytesIO(z.read("dataset_02052023.xlsx"))) as book:
        words = ["".join(w.itertext()) for w in ElementTree.fromstring(book.read("xl/sharedStrings.xml"))]
        rows = ElementTree.fromstring(book.read("xl/worksheets/sheet1.xml")).find("{*}sheetData")
        items = []
        for row in rows:
            values = {}
            for c in row:
                value = c.findtext("{*}v")
                if value is not None:
                    values[c.get("r").rstrip("0123456789")] = (
                        words[int(value)] if c.get("t") == "s" else float(value))
            if values:
                items.append(values)
    return pd.DataFrame(items[1:]).rename(columns=items[0])


def _cobot(z):
    d = _robot_frame(z)
    stamp = pd.to_datetime(d.Timestamp.str.strip('"'), format="ISO8601")
    cycle = d["cycle "].to_numpy()
    _require(stamp.is_monotonic_increasing and len(d) == 7409, "Unexpected robot log")
    # The cycle counter briefly goes backwards inside the test block.
    phase = np.column_stack([np.where(cycle >= 210, 2, cycle >= c) for c in (160, 170, 180)])
    _require(np.all(np.diff(phase, axis=0) >= 0), "Cycle splits must also be chronological")
    phase[np.isin(cycle, [159, 169, 179, 209])] = -1
    inputs = d.iloc[:, 2:20]
    _require(inputs.columns[0] == "Current_J0" and inputs.columns[-1] == "Speed_J5"
             and d.grip_lost.isin([0, 1]).all(), "Unexpected robot fields")
    phase[inputs.isna().any(axis=1)] = -1
    return inputs.to_numpy(), d.grip_lost, phase


def _room(z):
    d = pd.read_csv(z.open("Occupancy_Estimation.csv"))
    stamp = pd.to_datetime(d.Date + " " + d.Time, format="%Y/%m/%d %H:%M:%S")
    _require(stamp.is_monotonic_increasing and stamp.is_unique, "Unexpected room samples")
    phase = _time(stamp, stamp, ("2017-12-23 10:00", "2017-12-23 13:00", "2017-12-23 16:00"),
                  "2018-01-10", gap="30min")
    inputs = d.drop(columns=["Date", "Time", "S5_CO2_Slope", "Room_Occupancy_Count"])
    return inputs.to_numpy(), d.Room_Occupancy_Count.ge(2), phase


def _wireless(z):
    a = np.loadtxt(z.open("wifi_localization.txt"))
    _require(a.shape == (2000, 8) and np.array_equal(a[:, 7], np.repeat([1, 2, 3, 4], 500)),
             "Unexpected arrangement of Wi-Fi blocks")
    # File order is available, elapsed physical time is not.
    i = np.arange(len(a)) % 500
    phase = np.column_stack([np.where(i >= 400, 2, i >= t) for t in (275, 300, 325)])
    for boundary in (275, 300, 325, 400, 500):
        phase[(i >= boundary - 10) & (i < boundary)] = -1
    return a[:, :7], a[:, 7] == 1, phase


def _glove(z):
    d = pd.read_csv(z.open("allUsers.lcl.csv"), na_values="?")
    _require(d.shape == (78096, 38) and d.iloc[0].eq(0).all(), "Unexpected marker file")
    d = d.iloc[1:]
    # Participant IDs 4 and 7 lack one posture. Retain the twelve complete protocols.
    d = d.loc[d.groupby("User").Class.transform("nunique").eq(5)]
    markers = np.ascontiguousarray(d.iloc[:, 2:], dtype=float).reshape(len(d), 12, 3)
    visible = np.isfinite(markers)
    count = visible[:, :, 0].sum(axis=1)
    _require(d.User.nunique() == 12 and np.all(count >= 3)
             and (visible == visible[:, :, :1]).all(), "Incomplete marker triplets")
    # The source provides no permanent marker identities.
    summary = [f(markers, axis=1) for f in (np.nanmin, np.nanmedian, np.nanmean, np.nanmax)]
    return np.column_stack([count, *summary]), d.Class.isin([3, 4]), _grouped(d.User, 391)


_READ = {"anuran": _anuran, "avila": _avila, "seoulbias": _seoul, "brumpark": _parking,
         "tetouan": _tetouan, "cobot": _cobot, "roomcount": _room, "wifiloc": _wireless,
         "glove": _glove}


def _finish(task, x, y, phase):
    valid = (phase >= 0).all(axis=1)
    x = np.array(x[valid], dtype=np.float64, order="C", copy=True)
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
    order = np.random.default_rng([247012, SOURCES[task][0]]).permutation(keep)
    return x[order], y[order], phase[order]


def load(task, replication=0):
    """Rows are fixed across repetitions. Only train/validation membership changes."""
    if task not in TASKS:
        raise ValueError("Unknown 247 UCI task")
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
