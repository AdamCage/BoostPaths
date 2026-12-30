"""Two UCI panels for 245. The only network operation is an explicit --fetch."""
import argparse
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "outputs/angle245/data"
TASKS = ("nino", "video")
SEEDS = (245011,)
TEST_SEED = 245000
TRAIN_SEED = 245001
VIDEO_SEED = 245003
SOURCES = {
    "nino": ("nino.zip", "345c0553201b3ea8963062b5ac38bde90b00898a418b3a7ff864e9e9efdc99c8"),
    "video": ("video.zip", "ad44644b8aca29ad06e29dfe03700e53ff95de007faf7b79eacb77f322629ee9"),
}
URLS = {
    "nino": "https://archive.ics.uci.edu/static/public/122/el+nino.zip",
    "video": ("https://archive.ics.uci.edu/static/public/335/"
              "online+video+characteristics+and+transcoding+time+dataset.zip"),
}
NINO = ("year", "day_of_year", "latitude", "longitude_east", "mer_winds",
        "humidity", "air_temperature", "sea_surface_temperature")
VIDEO = ("duration", "bitrate", "bitrate(video)", "height", "width", "frame rate",
         "frame rate(est.)")
FIELDS = {"nino": NINO, "video": VIDEO}
MISSING = -999.
# Inner training rows, validation rows, test rows, train and test profile counts.
SIZES = {"nino": (86483, 35551, 27417, 122034, 27417),
         "video": (82701, 21921, 27158, 98941, 25550)}


def digest(*arrays):
    checksum = sha256()
    for a in arrays:
        checksum.update(str((a.shape, a.dtype.str)).encode())
        checksum.update(np.ascontiguousarray(a).view("u1"))
    return checksum.hexdigest()


def _check(path, task):
    checksum = sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024**2):
            checksum.update(chunk)
    if checksum.hexdigest() != SOURCES[task][1]:
        raise ValueError(f"{task} source SHA-256 mismatch")


def fetch(task):
    """Use a new local file only after checking the bytes. Never replace a source."""
    dest = CACHE / SOURCES[task][0]
    if dest.exists():
        _check(dest, task)
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=CACHE, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        with urlopen(URLS[task], timeout=300) as response, tmp.open("wb") as stream:
            while chunk := response.read(1024**2):
                stream.write(chunk)
        _check(tmp, task)
        try:
            dest.hardlink_to(tmp)
        except FileExistsError:
            _check(dest, task)
    finally:
        tmp.unlink(missing_ok=True)


def _profiles(x):
    """Normalize signed zero and check equality whenever two row hashes match."""
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite feature")
    x[x == 0.] = 0.
    h = pd.util.hash_pandas_object(pd.DataFrame(x), index=False).to_numpy()
    idx = h.argsort()
    same = np.flatnonzero(h[idx[1:]] == h[idx[:-1]])
    if same.size and not np.array_equal(x[idx[same]], x[idx[same+1]]):
        raise ValueError("Profile hash collision")
    return h


def _era(dates):
    """0 = fit, 1 = validation, 2 = test. Two excluded Decembers are -1."""
    d = np.asarray(dates, dtype="datetime64[D]")
    if np.isnat(d).any():
        raise ValueError("Missing observation date")
    out = np.full(len(d), -1, dtype=np.int64)
    out[d < np.datetime64("1994-12-01")] = 0
    out[(d >= np.datetime64("1995-01-01")) & (d < np.datetime64("1996-12-01"))] = 1
    out[d >= np.datetime64("1997-01-01")] = 2
    return out


def _nino(path):
    names = ("obs", "yy", "month", "day", "date", "latitude", "longitude",
             "zon", "mer_winds", "humidity", "air_temperature", "sea_surface_temperature")
    with ZipFile(path) as archive, archive.open("tao-all2.dat.gz") as stream:
        with gzip.GzipFile(fileobj=stream) as raw:
            frame = pd.read_csv(raw, sep=r"\s+", header=None, names=names, na_values=["."])
    if (frame.shape != (178080, 12) or frame.zon.count() != 152917
            or not frame.date.eq(10000*frame.yy + 100*frame.month + frame.day).all()
            or not frame.yy.between(80, 98).all()):
        raise ValueError("Unexpected buoy archive")
    frame = frame.loc[frame.zon.notna()].copy()
    dates = pd.to_datetime(dict(year=1900+frame.yy, month=frame.month, day=frame.day))
    part = _era(dates)
    frame["year"] = dates.dt.year
    frame["day_of_year"] = dates.dt.day_of_year
    frame["longitude_east"] = frame.longitude % 360.
    # No interpolation across time. A fixed out-of-domain code, not a statistic
    # fitted on future blocks. The orthogonal wind component is always observed.
    if (frame.loc[:, list(NINO[:5])].isna().any().any()
            or frame.duplicated(["year", "day_of_year", "latitude", "longitude_east"]).any()):
        raise ValueError("Invalid date or location")
    x = frame.loc[:, list(NINO)].fillna(MISSING).to_numpy(dtype=np.float64, copy=True)
    y = (frame.zon.to_numpy() > 0).astype(np.int64)
    keep = part >= 0
    return x[keep], y[keep], part[keep]


def _components(ids, profiles):
    """Transitive closure of equality of either ID or profile. No labels."""
    codes, unique = pd.factorize(ids, sort=False)
    if len(codes) != len(profiles) or not len(codes) or np.any(codes < 0):
        raise ValueError("Invalid ID vector")
    parent = list(range(len(unique)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    order = np.argsort(profiles, kind="stable")
    same = np.flatnonzero(profiles[order[1:]] == profiles[order[:-1]])
    for i in same:
        u, v = find(int(codes[order[i]])), find(int(codes[order[i+1]]))
        if u != v:
            parent[max(u, v)] = min(u, v)
    representatives = np.array([find(i) for i in range(len(unique))], dtype=np.int64)
    return representatives[codes]


def _held(blocks, seed):
    ids = np.unique(blocks)
    if len(ids) < 2:
        raise ValueError("Too few independent components")
    chosen = np.random.default_rng(seed).permutation(ids)[:(len(ids)+4)//5]
    return np.isin(blocks, chosen)


def _group_parts(blocks, seed):
    test = _held(blocks, VIDEO_SEED)
    parts = np.full(len(blocks), 2, dtype=np.int64)
    parts[~test] = _held(blocks[~test], seed).astype(np.int64)
    return parts


def _video(path):
    # Parse metadata only. The URL column and the separate measurements file
    # have no role, and no link in the archive is accessed.
    cols = ("id", *VIDEO, "codec", "category")
    with ZipFile(path) as archive, archive.open("youtube_videos.tsv") as stream:
        frame = pd.read_csv(stream, sep="\t", usecols=cols, quoting=csv.QUOTE_NONE,
                            keep_default_na=False, dtype={"id": str})
    if (tuple(frame.columns) != cols or len(frame) != 168286 or frame.id.nunique() != 25489
            or not frame.id.str.len().eq(11).all() or frame.category.nunique() != 16
            or not frame.groupby("id").category.nunique().eq(1).all()):
        raise ValueError("Unexpected video metadata")
    # Merge IDs and exact profiles before filtering, including any indirect
    # links via excluded formats. No ordinal coding of the codec or category.
    x = frame.loc[:, list(VIDEO)].to_numpy(dtype=np.float64, copy=True)
    profiles = _profiles(x)
    blocks = _components(frame.id, profiles)
    valid = ((x > 0).all(axis=1) & (x[:, 2] <= x[:, 1]) & frame.codec.ne("none").to_numpy())
    rows = np.flatnonzero(valid)
    keep = rows[~frame.iloc[rows].duplicated(["id", *VIDEO]).to_numpy()]
    ids = frame.id.to_numpy()[keep]
    y = frame.category.eq("Music").to_numpy(dtype=np.int64)
    if (len(rows) != 132482 or len(keep) != 131780 or len(np.unique(ids)) != 25406
            or len(np.unique(profiles[keep])) != 124491):
        raise ValueError("Video eligibility or parsing changed")
    return x[keep], y[keep], ids, blocks[keep]


def _assert_disjoint(values, parts):
    taken = [np.unique(values[parts == k]) for k in range(3)]
    if sum(map(len, taken)) != len(np.unique(values)):
        raise ValueError("Overlapping parts")


def load(task, seed):
    """Return seven arrays and JSON-compatible metadata in the 243 layout."""
    if task not in TASKS or not isinstance(seed, (int, np.integer)) or seed not in SEEDS:
        raise ValueError("Unknown 245 task or seed")
    seed = int(seed)
    path = CACHE / SOURCES[task][0]
    _check(path, task)
    if task == "nino":
        x, y, parts = _nino(path)
    else:
        x, y, ids, blocks = _video(path)
        parts = _group_parts(blocks, seed)
        _assert_disjoint(blocks, parts)
        _assert_disjoint(ids, parts)
    profiles = _profiles(x)
    _assert_disjoint(profiles, parts)
    a, b = np.flatnonzero(parts < 2), np.flatnonzero(parts == 2)
    a = a[np.random.default_rng(TRAIN_SEED).permutation(len(a))]
    perm = np.random.default_rng(TEST_SEED).permutation(len(b)).astype(np.int64)
    b = b[perm]
    tr, va = (np.flatnonzero(parts[a] == k).astype(np.int64) for k in (0, 1))
    n, m, p = len(a), len(b), x.shape[1]
    count, test_count = len(np.unique(profiles[a])), len(np.unique(profiles[b]))
    if (p != len(FIELDS[task]) or not np.array_equal(np.sort(np.r_[tr, va]), np.arange(n))
            or any(set(y[parts == k]) != {0, 1} for k in (0, 1, 2))):
        raise ValueError("Invalid split or classes")
    if (len(tr), len(va), m, count, test_count) != SIZES[task]:
        raise ValueError("Changed sample sizes")
    groups = np.arange(p, dtype=np.int64)
    data = tuple(map(np.ascontiguousarray, (x[a], y[a], x[b], y[b], tr, va, groups)))
    summary = dict(task=task, seed=seed, n_train=n, n_test=m, features=p, groups=p,
                   n_inner=len(tr), n_valid=len(va), train_positive=int(y[a].sum()),
                   test_positive=int(y[b].sum()), inner_positive=int(y[a[tr]].sum()),
                   valid_positive=int(y[a[va]].sum()), missing_train=0, missing_test=0,
                   profiles_train=count, profiles_test=test_count, overlap=0,
                   source_sha256=SOURCES[task][1], data_hash=digest(*data[:4]),
                   split_hash=digest(tr, va), test_order_hash=digest(perm), groups_hash=digest(groups))
    return data, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Download missing archives first")
    args = parser.parse_args()
    for task in TASKS:
        if args.fetch:
            fetch(task)
        print(json.dumps(load(task, SEEDS[0])[1], sort_keys=True))

