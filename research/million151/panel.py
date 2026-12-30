"""UCI 116 scale probe. Numeric matrix of published codes, no fitted transformations."""
from hashlib import file_digest
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from shutil import copyfileobj
import tempfile

import numpy as np
import pandas as pd


ROOT = Path("outputs/million151")
RAW = Path("outputs/confirm068/bench/usc90.zip")
CACHE = ROOT/"profiles.npy"
SHA = "a9a1b84168456ab65b0f2fba7df2c1025aac15b61cd9667c6459f83dcf30b61a"
URL = "https://archive.ics.uci.edu/static/public/116/us+census+data+1990.zip"
FIELDS = ["dAge", "iCitizen", "iClass", "iEnglish", "dHour89", "dHours", "dIndustry", "iLang1",
          "iMarital", "dOccup", "dPOB", "iSchool", "dWeek89", "iYearsch", "dAncstry1", "dAncstry2"]
SIZE = 1_300_000
SEED = 151011


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def prepare():
    ROOT.mkdir(exist_ok=True, parents=True)
    path = RAW if RAW.exists() else ROOT/RAW.name
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=ROOT, delete=False) as temp, urlopen(URL, timeout=180) as src:
            copyfileobj(src, temp)
        if digest(Path(temp.name)) != SHA:
            raise ValueError("Invalid source")
        Path(temp.name).replace(path)
    if digest(path) != SHA:
        raise ValueError("Changed source")
    with ZipFile(path) as archive, archive.open("USCensus1990.data.txt") as stream:
        d = pd.read_csv(stream, usecols=["caseid", "iMobility", *FIELDS], dtype=np.int32)
    if not d.caseid.is_unique:
        raise ValueError("Repeated case ID")
    adults = d.loc[d.dAge >= 3]
    if set(adults.iMobility.unique()) != {1, 2} or len(adults) < SIZE:
        raise ValueError("Unexpected mobility codes or adult population")
    selected = np.random.default_rng(SEED).choice(len(adults), size=SIZE, replace=False)
    sample = adults.iloc[selected]
    features = sample[FIELDS]
    # The hash ignores row IDs and labels. Identical profiles always share a partition.
    folds = pd.util.hash_pandas_object(features, index=False).to_numpy() % 25
    buf = np.column_stack((features.to_numpy(), sample.iMobility.to_numpy()-1, folds.astype(int)))
    if buf.min() < 0 or buf.max() > 255:
        raise ValueError("Unexpected raw range")
    with tempfile.NamedTemporaryFile(dir=ROOT, delete=False) as tmp:
        np.save(tmp, buf.astype(np.uint8), allow_pickle=False)
    tmp = Path(tmp.name)
    if CACHE.exists():
        if digest(tmp) != digest(CACHE):
            raise ValueError("Existing prepared data differ")
        tmp.unlink()
    else:
        tmp.replace(CACHE)
    print("Source rows, eligible, selected:", len(d), len(adults), len(buf))
    print(details())


def details():
    z = np.load(CACHE, mmap_mode="r", allow_pickle=False)
    if z.shape != (SIZE, len(FIELDS)+2) or z.dtype != np.uint8:
        raise ValueError("Invalid cache")
    f = z[:, -1]
    groups = {"inner": f >= 8, "valid": (f >= 4) & (f < 8), "test": f < 4}
    if (f >= 25).any() or any(set(np.unique(z[rows, -2])) != {0, 1} for rows in groups.values()):
        raise ValueError("Invalid design")
    return dict(raw=SHA, cache=digest(CACHE), columns=FIELDS, seed=SEED,
                **{name: int(mask.sum()) for name, mask in groups.items()})


def load():
    buf = np.load(CACHE, allow_pickle=False)
    mask = buf[:, -1] >= 4
    x = np.ascontiguousarray(buf[mask, :-2], dtype=float)
    y = buf[mask, -2].astype(int)
    test = np.ascontiguousarray(buf[~mask, :-2], dtype=float)
    yt = buf[~mask, -2].astype(int)
    tr = np.flatnonzero(buf[mask, -1] >= 8)
    val = np.flatnonzero(buf[mask, -1] < 8)
    return x, y, test, yt, tr, val


if __name__ == "__main__":
    prepare()
