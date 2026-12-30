"""Study 169. Fixed OpenML tasks with official repeat 0/fold 0 test rows."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import pandas as pd


REAL = ("electricity", "cpu_act", "wind", "numerai", "runwalk", "shipping")
SIM = ("2dplanes", "ailerons", "puma32h", "kin8nm", "bank32nh")
TASKS = REAL + SIM
CACHE = Path("outputs/suite169/standard")


@dataclass(frozen=True)
class Source:
    task: int
    rows: int
    target: str
    positive: str
    path: str
    data_hash: str
    split_hash: str


SOURCES = {
    "electricity": Source(219, 45312, "class", "UP", "2419/electricity.arff",
        "2d86fbc74c69a5c04bcde0119bce280dd6d8efa0115987edc75b77ccf024d7f2",
        "aac0d566920a997af13d19e46417e1cf9f519fb6383840a124bd7400a0e5aed3"),
    "cpu_act": Source(3627, 8192, "binaryClass", "P", "53295/cpu_act.arff",
        "b9f6e59716756f9b951d1629bb7a2722b4c834989f519ce1c05b41ad6f34d37d",
        "d812ee635b59790e940d5f242d9181c3265e577637eccfee23c168e92a0209f6"),
    "wind": Source(3712, 6574, "binaryClass", "P", "53381/wind.arff",
        "aeea9efc5d7eebed8616b8c5368ae20e5b7cec54f2306650f1062606d773f063",
        "03dc9bd1a030e528ed937ef8fb1da49aaede809b21b3335506c99442dbf8f41c"),
    "numerai": Source(167120, 96320, "attribute_21", "1", "2160285/numerai28.6.arff",
        "df837470119d913b9291342efe4b19abcb302c80bb86b5e372ededc4591b9d14",
        "42e3d9484f3962340f4a368dfccc9ca0a09701209b97fd8f2f678af03683f338"),
    "runwalk": Source(361342, 88588, "activity", "1", "16788738/Run_or_walk_information.arff",
        "57c315131a2421a194754298945051781609e2729db6c5a1396457fcc0042dce",
        "9154b0c0d09d37472f30aef2903eb36195133c22bb121a52b0efb4d50e11938d"),
    "shipping": Source(363632, 10999, "ArrivedLate", "Yes", "22125235/E-CommereShippingData.arff",
        "2cfe74fbc7ff64647d1cd1b20f0e527d745a08038f4b7f4b7f96ac73b6f2d48c",
        "e009d41940b7393745e47ad67a7ce6c75b4c6858ea1d0b66ee8532ac2713ceb5"),
    "2dplanes": Source(3593, 40768, "binaryClass", "P", "53261/2dplanes.arff",
        "16fde386c737ce6535a7d5e045fb9ec3fc8e67e5211300d336126e2782e436d3",
        "ec75fe56f500283806227fcc0984ed547ad51c4652de76bd7b0e33dbd29326ed"),
    "ailerons": Source(3600, 13750, "binaryClass", "P", "53268/ailerons.arff",
        "49149962057fab003f39f926da770dbb74923b5aef6260ecfd21ce95fe90e1bf",
        "5c09d2b539f70249eb27e27d5511e11868b806e67046149f1c107a3f8dd7b01e"),
    "puma32h": Source(3618, 8192, "binaryClass", "P", "53286/puma32H.arff",
        "cb5fca408ac724b81b97fb271487dd103c913b33cac6fd47b5e9b25f0853873c",
        "4b394c486a0dd7a1259753dc4c9dae8484e117310e57177ceeb6072496518b7e"),
    "kin8nm": Source(3672, 8192, "binaryClass", "P", "53341/kin8nm.arff",
        "975a0af3f1dabc71fab028a5e1e5949b3261b63006cce6ee183e242c10cbfedf",
        "329c169beb4348f82b7f334a0ceaa4456067c7eefff14adabc5c7649e7228ec8"),
    "bank32nh": Source(3698, 8192, "binaryClass", "P", "53367/bank32nh.arff",
        "b3deed3c85b97e78d0f1da639a204ede143470370b2b608f2f2f3b60244012e5",
        "c000c9c9cca46a531e9751697b36e24e6bbe8f47bf7030eb98e8e0f0aee90824"),
}


def _get(source, kind):
    tid = source.task
    if kind == "split":
        url = f"https://openml.org/api_splits/get/{tid}/Task_{tid}_splits.arff"
        expected = source.split_hash
    elif kind == "data":
        url = f"https://openml.org/data/v1/download/{source.path}"
        expected = source.data_hash
    else:
        raise ValueError(kind)
    path = CACHE / f"{tid}_{kind}.arff"
    if path.is_file():
        blob = path.read_bytes()
        if sha256(blob).hexdigest() != expected:
            raise ValueError(f"{path} SHA-256 mismatch")
        return blob
    with urlopen(url, timeout=180) as response:
        blob = response.read()
    if sha256(blob).hexdigest() != expected:
        raise ValueError(f"{url} SHA-256 mismatch, need {expected}")
    CACHE.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=CACHE, delete=False) as tmp:
        tmp.write(blob)
    Path(tmp.name).replace(path)
    return blob


def _arff(blob, nrows=None):
    """The pinned files are dense CSV with unquoted names and no missing cells."""
    stream = BytesIO(blob)
    names, nominal = [], []
    for line in stream:
        line = line.strip()
        if line.lower().startswith(b"@attribute "):
            _, name, kind = line.decode().split(maxsplit=2)
            names.append(name)
            if kind.startswith("{"):
                nominal.append(name)
        elif line.lower() == b"@data":
            break
    frame = pd.read_csv(stream, names=names, nrows=nrows, na_values=["?"],
                        dtype={name: str for name in nominal}, float_precision="round_trip")
    if frame.isna().any().any():
        raise ValueError("Unexpected missing cells in OpenML files")
    return frame, nominal


def _official_test(blob, n):
    # The first block in each pinned split file is exactly repeat 0, fold 0.
    block, _ = _arff(blob, nrows=n)
    if (not block[["repeat", "fold"]].eq(0).all().all()
            or not np.array_equal(np.sort(block["rowid"]), np.arange(n))
            or set(block["type"]) != {"TRAIN", "TEST"}):
        raise ValueError("Invalid OpenML repeat 0 / fold 0")
    return block.sort_values("rowid")["type"].eq("TEST").to_numpy(dtype=bool)


def _read(name):
    source = SOURCES[name]
    df, nominal = _arff(_get(source, "data"))
    if (len(df) != source.rows or not 5 <= len(df.columns) <= 65
            or source.target not in nominal or df[source.target].nunique() != 2):
        raise ValueError("Unexpected source schema")
    y = df.pop(source.target).eq(source.positive).to_numpy(dtype=np.int64)
    if name == "electricity":
        df = df.drop(columns="nswprice")
    if name == "shipping":
        df = df.drop(columns=["Customer_care_calls", "Customer_rating", "Gender"])
    test = _official_test(_get(source, "split"), len(df))
    return df, y, test, set(nominal).intersection(df.columns)


def _profiles(df):
    return df.groupby(list(df.columns), sort=False).ngroup().to_numpy(dtype=np.int64)


def _partition(df, test):
    key = _profiles(df)
    keep = ~np.isin(key, key[test])
    ids, counts = np.unique(key[keep], return_counts=True)
    if len(ids) < 2:
        raise ValueError("Too few training profiles")
    order = np.random.default_rng(169011).permutation(len(ids))
    count = 1 + np.argmin(np.abs(5 * np.cumsum(counts[order])[:-1] - keep.sum()))
    valid = np.isin(key[keep], ids[order[:count]])
    tr = np.flatnonzero(~valid).astype(np.int64)
    val = np.flatnonzero(valid).astype(np.int64)
    return keep, tr, val


def _encode(df, nominal, fit):
    blocks, groups = [], []
    for i, name in enumerate(df.columns):
        col = df[name]
        if name in nominal:
            levels = sorted(col.iloc[fit].unique())
            part = np.column_stack([col.eq(level).to_numpy(dtype=np.float64) for level in levels])
        else:
            part = col.to_numpy(dtype=np.float64)[:, None]
        blocks.append(part)
        groups.extend([i] * part.shape[1])
    return np.column_stack(blocks), np.asarray(groups, dtype=np.int64)


def load(name):
    """Return x, y, test, yt, tr, val, groups. Indices tr and val refer to x."""
    df, y, test, nominal = _read(name)
    keep, tr, val = _partition(df, test)
    train = np.flatnonzero(keep)
    full, groups = _encode(df, nominal, train[tr])
    if len(df.columns) < 4 or full.shape[1] > 128 or not np.isfinite(full).all():
        raise ValueError("Invalid encoded data")
    parts = (train[tr], train[val], np.flatnonzero(test))
    if any(not np.array_equal(np.unique(y[rows]), [0, 1]) for rows in parts):
        raise ValueError("Missing class in a split")
    keys = _profiles(pd.DataFrame(full))
    if sum(np.unique(keys[rows]).size for rows in parts) != np.unique(keys[keep | test]).size:
        raise ValueError("A final encoded profile occurs in multiple parts")
    return full[keep], y[keep], full[test], y[test], tr, val, groups
