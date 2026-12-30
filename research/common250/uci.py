"""Eight UCI collections for study 250. Network only on --fetch."""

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


CACHE = Path(__file__).resolve().parents[2] / "outputs/common250/uci"
SOURCES = {
    "bayclass": (204, "pems+sf",
                  "371d15048b5401026396d4587e5f9be79792e06d74f7a42a0ec84975e692147e"),
    "harstairs": (240, "human+activity+recognition+using+smartphones",
                  "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"),
    "roommove": (348, "indoor+user+movement+prediction+from+rss+data",
                  "c657ee8635275145b11c9e4ed3b4647b876f8acb638e61e7b1a6a18f27e0472a"),
    "rfclutter": (480, "2+4+ghz+indoor+channel+measurements",
                  "b310889ad2429b414846fd3ff96c0c37ec0de63429912281536776e60d094e16"),
    "vestibule": (586, "ble+rssi+dataset+for+indoor+localization",
                  "ee6f1fd4b1b7f357a38ceaa366b7bbb8463806af2b81ab15a5792a21b82de6f0"),
    "vaflow": (734, "traffic+flow+forecasting-1",
                  "b09ebe53ec44228bfd008d35fb34d12174b5523f7a735d159d9eea326163bc45"),
    "latencyup": (859, "image+recognition+task+execution+times+in+mobile+edge+computing",
                  "23716d6985bdcf24c74b9c8f0d8887bbcb56a110796af78a0778e30f08628527"),
    "piractive": (1101, "pirvision_fog_presence_detection",
                  "533d94c08c0953fde890f03107b238ce41457ba74bf50e256ca89023646fd605"),
}
TASKS = tuple(SOURCES)
FIELD_GROUPS = {"harstairs": tuple(range(6)) * 4}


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


def _stack(parts):
    return tuple(np.concatenate(v, axis=0) for v in zip(*parts, strict=True))


def _schedule(start, end, bounds, gap=0):
    """No observed history or forecast interval can straddle a role boundary."""
    keep = np.ones(len(start), dtype=bool)
    for boundary in bounds:
        keep &= (end < boundary - gap) | (start >= boundary)
    phases = np.column_stack([np.where(start >= bounds[-1], 2, start >= b) for b in bounds[:-1]])
    phases[~keep] = -1
    return phases


def _bayclass(archive):
    # The published split repeats 79 whole days between train and test.
    def integers(name):
        return np.fromstring(archive.read(name).strip().strip(b"[]"), dtype=int, sep=" ")

    index = integers("randperm") - 1
    _require(np.array_equal(np.sort(index), np.arange(440)), "Invalid daily order")
    by_day, labels, hashes = {}, {}, {}
    for split, count in (("train", 267), ("test", 173)):
        y = integers(f"PEMS_{split}labels")
        _require(y.shape == (count,) and set(y) == set(range(1, 8)), "Invalid daily labels")
        with archive.open("PEMS_" + split) as daily:
            for line, label in zip(daily, y, strict=True):
                i = index[len(hashes)]
                hashes[i] = sha256(line).digest()
                labels[i] = label
                if i < 267:
                    signals = line.strip().strip(b"[]").split(b";")
                    _require(len(signals) == 963, "Station count")
                    triples = [v for k in range(0, 963, 32) for v in signals[k:k+3]]
                    a = np.fromstring(b" ".join(triples), sep=" ").reshape(31, 3, 24, 6)
                    by_day[i] = a.mean(axis=(1, 3))
    _require(len(set(hashes.values())) == 267 and all(
        hashes[i] == hashes[i-267] and labels[i] == labels[i-267] for i in range(267, 440)),
        "Unexpected duplicate-day layout")
    day = np.arange(267)
    phase = _schedule(day, day, (120, 140, 160, 213), gap=7)
    return _stack([(by_day[i], np.full(31, labels[i] == 7), np.tile(phase[i], (31, 1)))
                   for i in day])


def _harstairs(archive):
    # Use the supplied inertial windows, excluding the dataset-wide scaled features.
    parts = []
    with ZipFile(BytesIO(archive.read("UCI HAR Dataset.zip"))) as data:
        for split in ("train", "test"):
            base = f"UCI HAR Dataset/{split}/"
            y = np.loadtxt(data.open(base + f"y_{split}.txt"), dtype=np.int64)
            person = np.loadtxt(data.open(base + f"subject_{split}.txt"), dtype=np.int64)
            subset = (y == 2) | (y == 3)
            channels = []
            for sensor in ("body_acc", "body_gyro"):
                for axis in "xyz":
                    name = base + f"Inertial Signals/{sensor}_{axis}_{split}.txt"
                    channels.append(np.loadtxt(data.open(name))[subset])
            a = np.stack(channels, axis=1)
            x = np.column_stack([a.mean(axis=2), a.std(axis=2), a.min(axis=2), a.max(axis=2)])
            role = np.column_stack([person[subset] % 5 == j for j in range(3)]).astype(np.int64)
            if split == "test":
                role[:] = 2
            parts.append((x, y[subset] == 2, role))
    return _stack(parts)


def _roommove(archive):
    # Each example is a non-overlapping half-second segment of one trajectory.
    def column(path):
        a = pd.read_csv(archive.open(path)).to_numpy()
        _require(np.array_equal(a[:, 0], np.arange(1, 315)), "Trajectory identifiers")
        return a[:, 1]
    y = column("dataset/MovementAAL_target.csv")
    site = column("groups/MovementAAL_DatasetGroup.csv")
    route = column("groups/MovementAAL_Paths.csv")
    parts = []
    for i, (label, env, path) in enumerate(zip(y, site, route, strict=True), start=1):
        a = pd.read_csv(archive.open(f"dataset/MovementAAL_RSS_{i}.csv")).to_numpy()
        _require(a.shape[1] == 4 and label in (-1, 1), "Movement measurements")
        x = a[:len(a)//4*4].reshape(-1, 16)
        phase = [2]*3 if env == 3 else [int(env == 1), int(env == 2), int(path in (1, 2))]
        parts.append((x, np.full(len(x), label == 1), np.tile(phase, (len(x), 1))))
    return _stack(parts)


def _rfclutter(archive):
    """Group all 10 sweeps per grid point, leaving entire buffer strips unassigned."""
    classes = {"Lab139_7.1": 1, "Corridor_rm155_7.1": 1,
               "Main_Lobby_7.1": 0, "Sport_Hall_7.1": 0}
    x, y, role = [], [], []
    for file in sorted(archive.namelist()):
        if not file.endswith(".csv"):
            continue
        _, _, site, grid, _ = file.split("/")
        band = int(grid[-4:-2]) // 3
        if int(grid[-4:-2]) % 3 == 2:
            continue
        # Power in S21 only, on 21 equally spaced frequencies across a single sweep.
        values = []
        for line in archive.read(file).splitlines()[3::30]:
            re, im = line.split(b";")[3:5]
            r, i = float(re), float(im)
            values.append(r*r + i*i)
        _require(len(values) == 21, "Unexpected frequency spacing")
        x.append(values)
        y.append(classes[site])
        role.append([2]*3 if band == 4 else [int(band == j) for j in range(3)])
    _require(len(x) == 4 * 10 * 14 * 10, "RF grid size")
    return x, y, np.array(role)


def _vestibule(archive):
    d = pd.read_csv(archive.open("raw_rssi.csv"))
    _require(d.groupby("name").locationStatus.nunique().eq(1).all(), "Tag changed area")
    rng = np.random.default_rng([250011, 586])
    parts = []
    for area in ("INSIDE", "IN_VESTIBULE", "OUTSIDE"):
        data = d.loc[d.locationStatus.eq(area)]
        tags = np.sort(data.name.unique())
        _require(len(tags) == 4, "Expected four transmitters per area")
        for group, tag in enumerate(rng.permutation(tags)):
            rows = data.loc[data.name.eq(tag)]
            a = rows.groupby("timestamp", sort=True)[["rssiOne", "rssiTwo"]].mean().to_numpy()
            x = a[:len(a)//5*5].reshape(-1, 10)
            phase = [2]*3 if group == 3 else [int(group == j) for j in range(3)]
            parts.append((x, np.full(len(x), area == "IN_VESTIBULE"), np.tile(phase, (len(x), 1))))
    return _stack(parts)


def _vaflow(archive):
    from scipy.io import loadmat

    m = loadmat(BytesIO(archive.read("traffic_dataset.mat")))
    history = np.concatenate([np.stack([f[:, :10].toarray() for f in m["tra_X_"+s][0]])
                              for s in ("tr", "te")])
    target = np.concatenate([m["tra_Y_"+s].T for s in ("tr", "te")])
    # In the actual archive y[t] is the newest recorded input at t+2, not t+1.
    _require(history.shape == (2101, 36, 10) and
             np.array_equal(history[:-1, :, 1:], history[1:, :, :-1]) and
             np.array_equal(target[:-2], history[2:, :, -1]), "Flow sequence alignment")
    i = np.arange(0, len(target), 2)
    raw = history[i].reshape(-1, 10)
    y = target[i].ravel() > raw[:, -1]
    # Remove dependence on positive affine normalization of each detector.
    scale = np.ptp(raw, axis=1, keepdims=True)
    x = (raw - raw.min(axis=1, keepdims=True)) / np.where(scale > 0, scale, 1.)
    # Time measured in indices of the target stream. Each history starts 11 steps earlier.
    phase = _schedule(i-11, i, (800, 900, 1000, 1261))
    return x, y, np.repeat(phase, 36, axis=0)


def _latencyup(archive):
    files = ("MacBookPro2", "MacBookPro1", "VM", "RasberryPi")
    parts = []
    with ZipFile(BytesIO(archive.read("TATDescriptionDataset.zip"))) as data:
        last = None
        for server, device in enumerate(files):
            d = pd.read_csv(data.open(f"TATDescriptionDataset/{device}.csv"))
            split = d.Time.str.split(expand=True)
            _require(split[1].eq("Nov").all() and split[2].eq("26").all()
                     and split[4].eq("2020").all(), "Unexpected session date")
            stamp = pd.to_datetime("2020-11-26 " + split[3], format="%Y-%m-%d %H:%M:%S")
            _require(stamp.is_monotonic_increasing and len(stamp) == 1000
                     and (last is None or stamp.iloc[0] > last), "Timing session order")
            last = stamp.iloc[-1]
            duration = d["Execution Time"].to_numpy()
            i = np.arange(12, len(d))
            prior = i[:, None] - np.arange(4, 13)
            x = duration[prior]
            stamp = stamp.to_numpy()
            age = (stamp[i, None] - stamp[prior]) / np.timedelta64(1, "s")
            phase = _schedule(server*1000 + i-12, server*1000 + i, (1800, 2000, 2200, 3000))
            phase[(age <= x+1.).any(axis=1)] = -1
            parts.append((x, duration[i] > np.median(x, axis=1), phase))
    return _stack(parts)


def _piractive(archive):
    a, b = [pd.read_csv(archive.open(f"pirvision_office_dataset{i}.csv")) for i in (1, 2)]
    _require(a.equals(b) and len(a) == 7651, "PIR copies differ")
    t = pd.to_datetime(a.Date + " " + a.Time, format="%Y-%m-%d %H:%M:%S")
    _require(t.is_monotonic_increasing and t.is_unique and set(a.Label) == {0, 1, 3}, "PIR layout")
    # Use relative ordering only. Day/month ambiguity does not affect the middle session.
    day = t.dt.normalize().unique()[1]
    bounds = [day + pd.Timedelta(hours=h) for h in (8, 10, 12, 15)]
    phase = _schedule(t, t + pd.Timedelta(seconds=4), bounds, gap=pd.Timedelta(minutes=10))
    return a[[f"PIR_{i}" for i in range(1, 56, 2)]], a.Label != 0, phase


_READ = {
    "bayclass": _bayclass, "harstairs": _harstairs, "roommove": _roommove,
    "rfclutter": _rfclutter, "vestibule": _vestibule, "vaflow": _vaflow,
    "latencyup": _latencyup, "piractive": _piractive,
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
    order = np.random.default_rng([250011, SOURCES[task][0]]).permutation(keep)
    return x[order], y[order], phase[order]


@lru_cache(maxsize=1)
def _load_once(task, path):
    with ZipFile(path) as archive:
        return _finish(task, *_READ[task](archive))


def load(task, replication=0):
    """Rows are fixed across repetitions. Only train/validation membership changes."""
    if task not in TASKS:
        raise ValueError("Unknown 250 UCI task")
    if type(replication) is not int or replication not in (0, 1, 2):
        raise ValueError("Expected replication 0, 1 or 2")
    path = _path(task)
    _verify(task, path)
    x, y, phase = _load_once(task, path)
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
