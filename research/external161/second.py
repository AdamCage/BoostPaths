"""Deterministic second panel for study 161. See second.md for selection rules."""

from hashlib import sha256
from pathlib import Path
import tempfile
from urllib.request import urlopen
import zipfile

import numpy as np
import pandas as pd


TASKS = ("shuttle", "nfdb", "gzh")
CACHE = Path("outputs/external161/second")
SOURCES = {
    "shuttle.zip": (
        "https://archive.ics.uci.edu/static/public/148/statlog+shuttle.zip",
        "a03e1f23755093eff5b8d9656f944ae3240a376065cf4360d090f5fe0aff9bef"),
    "nfdb.zip": (
        "https://cwfis.cfs.nrcan.gc.ca/downloads/nfdb/fire_pnt/current_version/NFDB_point_txt.zip",
        "9eb4773dfc60cfcfe7d76efa0f2470cdd341f4967fbec8084041f3fab87f8be3"),
    "gzh.csv.gz": (
        "https://zooniverse-data.s3.amazonaws.com/galaxy-zoo-hubble/gz_hubble_main.csv.gz",
        "6fb2fd8bee77779dd3ec0ec6dce86448b2a38af34c463af4d52cc6457c5e49ab"),
    "photometry.csv": (
        "https://zooniverse-data.s3.amazonaws.com/galaxy-zoo-hubble/metadata/csv/metadata_main.csv",
        "fbaee78e0e0d5c042c190c3d0af8119fff07fb49b8fa70050a952f39bc31a9d0"),
}


def _source(name):
    url, expected = SOURCES[name]
    path = CACHE / name
    if not path.is_file():
        CACHE.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=120) as response:
            data = response.read()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"{name} download changed, need original SHA-256 {expected}")
        with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as tmp:
            tmp.write(data)
        Path(tmp.name).replace(path)
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"{name} cache differs from SHA-256 {expected}")
    return path


def _holdout(keys, rng):
    """Select whole blocks, targeting 20% by row count, independently of labels."""
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    order = rng.permutation(len(counts))
    prefix = 1 + np.argmin(np.abs(5 * np.cumsum(counts[order])[:-1] - len(keys)))
    return np.isin(inverse.reshape(-1), order[:prefix])


def _folds(keys, rng):
    test = _holdout(keys, rng)
    assignment = test.astype(np.int64) * 2
    assignment[~test] = _holdout(keys[~test], rng)
    return assignment


def _median_fill(values, folds):
    """Preserve flags for the two physically invalid size measurements."""
    out = values.copy()
    # 999 is a legitimate pixel count in ISOAREA_IMAGE_HI.
    missing = ~np.isfinite(out) | (out <= 0)
    if missing[:, [0, 1, 2, 4, 5]].any():
        raise ValueError("Unexpected invalid catalogue values")
    out[missing] = np.nan
    center = np.nanmedian(out[folds == 0], axis=0)
    return np.column_stack((np.where(missing, center, out), missing[:, [3, 6]]))


def _prepare(values, y, folds, groups):
    x = np.asarray(values, dtype=np.float64)
    labels = np.asarray(y, dtype=np.int64)
    groups = np.asarray(groups, dtype=np.int64)
    if (len(x) > 300_000 or not np.isfinite(x).all() or x.shape[1] > 32
            or groups.shape != (x.shape[1],) or len(labels) != len(x)
            or not np.array_equal(np.unique(folds), [0, 1, 2])
            or any(not np.array_equal(np.unique(labels[folds == k]), [0, 1]) for k in range(3))):
        raise ValueError("Invalid 161 dataset")
    profiles = pd.util.hash_pandas_object(pd.DataFrame(x), index=False).to_numpy()
    if sum(len(np.unique(profiles[folds == i])) for i in range(3)) != len(np.unique(profiles)):
        raise ValueError("A final feature profile crosses folds")
    train = folds != 2
    tr, val = (np.flatnonzero(folds[train] == k).astype(np.int64) for k in (0, 1))
    return x[train], labels[train], x[~train], labels[~train], tr, val, groups


def _uncompress(data):
    """Read the fixed Unix compress stream embedded in the UCI archive."""
    if data[:3] != b"\x1f\x9d\x90":
        raise ValueError("Unsupported .Z header")
    start = pos = 24
    width = 9
    codes = [bytes((i,)) for i in range(256)]+[b""]
    old = b""
    output = bytearray()
    while pos+width <= 8*len(data):
        at, shift = divmod(pos, 8)
        code = (int.from_bytes(data[at:at+3], "little") >> shift) & ((1 << width)-1)
        pos += width
        if code != 256:
            if code < len(codes):
                new = codes[code]
            elif code == len(codes) and old:
                new = old+old[:1]
            else:
                raise ValueError("Invalid .Z code")
            output.extend(new)
            if old and len(codes) < 65536:
                codes.append(old+new[:1])
            old = new
            if len(codes) < (1 << width) or width == 16:
                continue
        # A reset or width change pads the current group of eight codes.
        pos += (start-pos) % (8*width)
        start = pos
        if code == 256:
            width, old = 9, b""
            del codes[257:]
        else:
            width += 1
    return bytes(output)



def _shuttle():
    with zipfile.ZipFile(_source("shuttle.zip")) as z:
        a = _uncompress(z.read("shuttle.trn.Z"))
        b = z.read("shuttle.tst")
    train = np.fromstring(a.decode("ascii"), sep=" ", dtype=np.int64).reshape(43500, 10)
    test = np.fromstring(b.decode("ascii"), sep=" ", dtype=np.int64).reshape(14500, 10)
    forbidden = set(map(tuple, test[:, 1:9]))
    train = train[[tuple(v) not in forbidden for v in train[:, 1:9]]]
    valid = _holdout(train[:, 1:9], np.random.default_rng(161011))
    folds = np.r_[valid.astype(np.int64), np.full(len(test), 2)]
    data = np.vstack((train, test))
    return _prepare(data[:, 1:9], data[:, 9] == 1, folds, np.arange(8))


def _nfdb():
    keys = ["NFDBFIREID", "LATITUDE", "LONGITUDE", "YEAR", "MONTH", "DAY", "REP_DATE",
            "CAUSE", "CAUSE2", "FIRE_TYPE", "PRESCRIBED"]
    with zipfile.ZipFile(_source("nfdb.zip")) as archive:
        with archive.open("NFDB_point_20260811.txt") as stream:
            df = pd.read_csv(stream, usecols=keys, keep_default_na=False, dtype="string",
                             encoding="utf-8-sig")
    for col in ("YEAR", "MONTH", "DAY", "LATITUDE", "LONGITUDE"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    date = pd.to_datetime(df.REP_DATE.str[:10], format="%Y-%m-%d", errors="coerce").dt
    ok = (df.CAUSE.isin(("N", "H")) & (df.CAUSE == df.CAUSE2)
          & df.PRESCRIBED.isin((" ", "0", "No")) & ~df.FIRE_TYPE.isin(("PB", "Prescribed Burn"))
          & df.YEAR.between(1992, 2024) & df.LATITUDE.between(40, 84)
          & df.LONGITUDE.between(-142, -50) & (df.YEAR == date.year)
          & (df.MONTH == date.month) & (df.DAY == date.day)
          & ~df.NFDBFIREID.duplicated(keep=False) & (df.NFDBFIREID.str.strip() != ""))
    df = df.loc[ok].copy()
    df["doy"] = date.day_of_year.loc[ok]
    fields = ["YEAR", "doy", "LATITUDE", "LONGITUDE"]
    df = df.loc[~df.duplicated(fields, keep=False)]
    x = df[fields].to_numpy(dtype=np.float64)
    folds = _folds(np.floor(x[:, 2:]).astype(np.int64), np.random.default_rng(161011))
    return _prepare(x, df.CAUSE == "N", folds, np.arange(4))


def _galaxies():
    ids = ["zooniverse_id", "survey_id", "imaging", "RA", "DEC"]
    feature = "t01_smooth_or_features_a02_features_or_disk_fraction"
    cols = ["A_IMAGE_HI", "B_IMAGE_HI", "MAG_BEST_HI", "FLUX_RADIUS_HI",
            "ISOAREA_IMAGE_HI", "KRON_RADIUS_HI", "FWHM_HI"]
    votes = pd.read_csv(_source("gzh.csv.gz"), dtype={"survey_id": "string"},
                        usecols=ids + ["Table", "total_count", feature])
    phot = pd.read_csv(_source("photometry.csv"), dtype={"survey_id": "string"}, usecols=ids+cols)
    if not (votes.zooniverse_id.is_unique and phot.zooniverse_id.is_unique and phot.survey_id.is_unique):
        raise ValueError("Nonunique catalogue ID")
    # Keep the first published photometry record at each position. No votes enter this choice.
    joined = phot.merge(votes, on=ids, how="inner", sort=False, validate="one_to_one")
    if (len(joined) != len(phot) or not (joined.Table == "hubble").all()
            or not (joined.total_count > 0).all() or not joined[feature].between(0, 1).all()):
        raise ValueError("Inconsistent Hubble catalogues")
    joined = joined.drop_duplicates(["RA", "DEC"])
    sky = joined[["RA", "DEC"]].to_numpy()
    blocks = np.floor(sky * 10).astype(np.int64)
    folds = np.empty(len(joined), dtype=np.int64)
    rng = np.random.default_rng(161011)
    survey = joined.imaging.to_numpy()
    for name in sorted(np.unique(survey)):
        subset = survey == name
        folds[subset] = _folds(blocks[subset], rng)
    return joined[cols].to_numpy(), joined[feature].to_numpy() > .5, folds, sky, survey


def load(name):
    """Return x, y, test, yt, tr, val, groups. Fold indices refer to x."""
    if name == "shuttle":
        return _shuttle()
    if name == "nfdb":
        return _nfdb()
    if name == "gzh":
        values, y, folds, _, _ = _galaxies()
        return _prepare(_median_fill(values, folds), y, folds, np.r_[np.arange(7), 3, 6])
    raise ValueError(f"Unknown task {name!r}")
