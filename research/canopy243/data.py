"""Three numeric panels for 243. No downloads on import or load()."""
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split


ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "outputs/canopy243/data"
SEEDS = (243011, 243029)
TASKS = ("sgemm", "cook", "year")
TEST_SEED = 243000
SOURCES = {
    "sgemm": ("sgemm.zip", "8d3ee0d82708df11b54debc6a4fbade77c604a047f019fa7940413032eb7b096"),
    "cook": ("cook.csv", "94eb612c600c14113e66b262b1224512c477084ae2e23527520b72dd0a745b2d"),
    "year": ("year.zip", "06f801af323bb7798e800583acce4ea1ed2697ac12c23f4424aea0a7a3d09e11"),
}
URLS = {
    "sgemm": "https://archive.ics.uci.edu/static/public/440/sgemm+gpu+kernel+performance.zip",
    "cook": ("https://datacatalog.cookcountyil.gov/resource/bcnq-qi2z.csv?"
             "$select=town_and_neighborhood,age,hd_sf,bldg_sf,rooms,beds,fbath,hbath,frpl,"
             "o_hare_noise,near_major_road,floodplain,garage_indicator"
             "&$where=tax_year=2018%20and%20multi_ind=0%20and%20modeling_group='SF'"
             "&$order=pin&$limit=450000"),
    "year": "https://archive.ics.uci.edu/ml/machine-learning-databases/00203/YearPredictionMSD.txt.zip",
}
COOK = ("age", "hd_sf", "rooms", "fbath", "hbath", "frpl", "o_hare_noise",
        "near_major_road", "floodplain")
SGEMM = ("MWG", "NWG", "KWG", "MDIMC", "NDIMC", "MDIMA", "NDIMB", "KWI",
         "VWM", "VWN", "STRM", "STRN", "SA", "SB")
YEAR_ARRAY = "ff4bf998503d9204008499801fffcc13313f0ca9f79548e780d4a05ad3d96274"
# Outer rows, test rows, width, distinct profiles on each side.
SIZES = {"sgemm": (193280, 48320, 14, 193280, 48320),
         "cook": (183413, 44827, 9, 183413, 44827),
         "year": (463715, 51630, 90, 463520, 51609)}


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
    """Explicit download. Never overwrite an existing source."""
    dest = CACHE / SOURCES[task][0]
    if dest.exists():
        _check(dest, task)
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=CACHE, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        with urlopen(URLS[task], timeout=1200) as response, tmp.open("wb") as stream:
            while chunk := response.read(1024**2):
                stream.write(chunk)
        _check(tmp, task)
        dest.hardlink_to(tmp)
    finally:
        tmp.unlink(missing_ok=True)


def _profiles(x):
    """Hash normalized rows and verify any putative duplicates by equality."""
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite feature")
    x[x == 0.] = 0.
    h = pd.util.hash_pandas_object(pd.DataFrame(x), index=False).to_numpy()
    p = h.argsort()
    same = np.flatnonzero(h[p[1:]] == h[p[:-1]])
    if same.size and not np.array_equal(x[p[same]], x[p[same+1]]):
        raise ValueError("Profile hash collision")
    return h


def _grouped(ids, seed):
    split = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed)
    a, b = next(split.split(ids, groups=ids))
    if np.intersect1d(ids[a], ids[b]).size:
        raise ValueError("Overlapping blocks")
    return a, b


def _cook(path):
    frame = pd.read_csv(path, usecols=[*COOK, "garage_indicator", "town_and_neighborhood"])
    if (len(frame) != 284824 or frame.isna().any().any()
            or not frame.garage_indicator.isin([0, 1]).all()):
        raise ValueError("Unexpected Cook archive")
    frame = frame[frame.hd_sf > 0].reset_index(drop=True)
    # Keep one representative per complete feature vector, selected before
    # splitting, independently of the garage indicator and the neighborhood.
    p = np.random.default_rng(243002).permutation(len(frame))
    frame = frame.iloc[p].drop_duplicates(subset=list(COOK))
    x = frame.loc[:, list(COOK)].to_numpy(dtype=np.float64, copy=True)
    y = frame.garage_indicator.to_numpy(dtype=np.int64)
    blocks = frame.town_and_neighborhood.to_numpy(dtype=np.int64)
    if x.shape != (228240, 9) or len(np.unique(blocks)) != 274:
        raise ValueError("Unexpected Cook profiles or neighborhoods")
    a, b = _grouped(blocks, 243003)
    return x, y, a, b, blocks


def _sgemm(path):
    with ZipFile(path) as archive, archive.open("sgemm_product.csv") as f:
        frame = pd.read_csv(f)
    times = tuple(f"Run{i} (ms)" for i in range(1, 5))
    if frame.shape != (241600, 18) or tuple(frame.columns) != SGEMM+times:
        raise ValueError("Unexpected configuration grid")
    x = frame.loc[:, list(SGEMM)].to_numpy(dtype=np.float64, copy=True)
    # The source records hundredths of a millisecond. Use exact integer
    # arithmetic to handle the observation on the 100 ms boundary.
    hundredths = 100.*frame.loc[:, list(times)].to_numpy(dtype=np.float64)
    if not np.allclose(hundredths, np.rint(hundredths), rtol=0., atol=1e-8):
        raise ValueError("Unexpected timing precision")
    t = np.sort(np.rint(hundredths).astype(np.int64), axis=1)
    y = (t[:, 1]+t[:, 2] <= 20000).astype(np.int64)
    p = np.random.default_rng(243003).permutation(len(x))
    return x, y, p[48320:], p[:48320], None


def _year_array(path):
    """Parse once, verify the uncompressed array independently on every load."""
    dest = CACHE / "year-v1.npy"
    if not dest.exists():
        with ZipFile(path) as archive, archive.open("YearPredictionMSD.txt") as stream:
            frame = pd.read_csv(stream, header=None, dtype=np.float64)
        raw = np.ascontiguousarray(frame.to_numpy())
        if digest(raw) != YEAR_ARRAY:
            raise ValueError("Changed Year parsing or source")
        with NamedTemporaryFile(dir=CACHE, delete=False) as handle:
            tmp = Path(handle.name)
        try:
            with tmp.open("wb") as f:
                np.save(f, raw, allow_pickle=False)
            try:
                dest.hardlink_to(tmp)
            except FileExistsError:
                pass  # Another worker filled the cache first.
        finally:
            tmp.unlink(missing_ok=True)
        del raw, frame
    raw = np.load(dest, mmap_mode="r", allow_pickle=False)
    if raw.shape != (515345, 91) or digest(raw) != YEAR_ARRAY:
        raise ValueError("Invalid cached Year array")
    return raw


def _year(path):
    raw = _year_array(path)
    x = np.ascontiguousarray(raw[:, 1:])
    y = (raw[:, 0] >= 2000.).astype(np.int64)
    return x, y, np.arange(463715), np.arange(463715, len(x)), None


def load(task, seed):
    """Return seven arrays and the same JSON-compatible audit fields as 233."""
    if task not in TASKS or not isinstance(seed, (int, np.integer)) or seed not in SEEDS:
        raise ValueError("Unknown 243 task or seed")
    seed = int(seed)
    path = CACHE / SOURCES[task][0]
    _check(path, task)
    x, y, a, b, blocks = {"cook": _cook, "sgemm": _sgemm, "year": _year}[task](path)
    h = _profiles(x)
    if task == "year":
        a = a[~np.isin(h[a], h[b])]
    perm = np.random.default_rng(TEST_SEED).permutation(len(b)).astype(np.int64)
    a = a[np.random.default_rng(243001).permutation(len(a))]
    b = b[perm]
    n, m, p = len(a), len(b), x.shape[1]
    left, right = h[a], h[b]
    count, test_count = len(np.unique(left)), len(np.unique(right))
    if (n, m, p, count, test_count) != SIZES[task]:
        raise ValueError(f"{task} sample sizes or profile counts changed")
    if np.intersect1d(left, right).size:
        raise ValueError("Overlapping train and test profiles")
    if blocks is not None:
        tr, va = _grouped(blocks[a], seed)
    elif n != count:
        tr, va = _grouped(left, seed)
    else:
        tr, va = train_test_split(np.arange(n), test_size=.2, stratify=y[a], random_state=seed)
    tr, va = np.sort(tr.astype(np.int64)), np.sort(va.astype(np.int64))
    if (not np.array_equal(np.sort(np.r_[tr, va]), np.arange(n))
            or np.intersect1d(left[tr], left[va]).size
            or any(set(np.unique(u)) != {0, 1} for u in (y[a[tr]], y[a[va]], y[b]))):
        raise ValueError("Invalid inner partition or classes")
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
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Download missing archives first")
    args = parser.parse_args()
    for name in TASKS:
        if args.fetch:
            fetch(name)
        for s in SEEDS:
            print(json.dumps(load(name, s)[1], sort_keys=True))
