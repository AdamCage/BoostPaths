"""233. Three published test sets. Cache only, no fitting or downloads."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[2]
TASKS = ("dota", "scania", "cellquality")
SEEDS = (233011, 233021)
TEST_SEED = 233000
SOURCES = {
    "dota": ("outputs/decision065/data/367.zip",
             "5bf3d2fe75c55ffba506f4aaee0d88684aa8e651f622ff32a0ec7928ae476717"),
    "scania": ("outputs/decision065/data/421.zip",
               "5504d0402f54faaf97ac0ca085a621645763f5cfea2eb29c592b057d43d4db89"),
    "cellquality": ("outputs/holdout088/modeldata_cells.csv",
                    "69d9aed0bd25f8614d622287ea49d3f18fc898e838b3bcefdf9dca52deb1e249"),
}
# Outer train rows, official test rows, fields, missing entries on both sides.
_SIZE = {"dota": (92650, 10294, 113, 0, 0), "scania": (60000, 16000, 170, 850015, 228680),
         "cellquality": (1009, 1010, 56, 0, 0)}


def digest(*arrays):
    checksum = sha256()
    for a in arrays:
        checksum.update(str((a.shape, a.dtype.str)).encode())
        checksum.update(np.ascontiguousarray(a).view("u1"))
    return checksum.hexdigest()


def _binary(values, negative, positive):
    if not values.isin([negative, positive]).all():
        raise ValueError("Invalid target code")
    return (values == positive).to_numpy(dtype=np.int64, copy=True)


def _dota(archive, name):
    with archive.open(name) as stream:
        frame = pd.read_csv(stream, header=None, dtype=np.int16)
    # Omit the outcome, cluster, game mode and game type.
    picks = frame.iloc[:, 4:].to_numpy()
    if not np.isin(picks, [-1, 0, 1]).all():
        raise ValueError("Invalid draft code")
    keep = ((picks == 1).sum(axis=1) == 5) & ((picks == -1).sum(axis=1) == 5)
    y = _binary(frame.iloc[:, 0], -1, 1)
    return np.ascontiguousarray(picks[keep], dtype=np.float64), y[keep]


def _aps(archive, name):
    with archive.open(name) as stream:
        skip = next(i for i, line in enumerate(stream) if line.startswith(b"class,"))
    with archive.open(name) as stream:
        frame = pd.read_csv(stream, skiprows=skip, na_values=["na"])
    y = _binary(frame.pop("class"), "neg", "pos")
    return np.array(frame, dtype=np.float64, order="C", copy=True), y, tuple(frame.columns)


def _read(task):
    name, expected = SOURCES[task]
    raw = (ROOT / name).read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"{task} source SHA-256 mismatch")
    if task == "cellquality":
        frame = pd.read_csv(BytesIO(raw))
        train = frame.pop("case")
        if not train.isin(["Train", "Test"]).all():
            raise ValueError("Invalid published split")
        inside = (train == "Train").to_numpy(dtype=bool)
        y = _binary(frame.pop("class"), "PS", "WS")
        x = frame.drop(columns=["rownames"]).to_numpy(dtype=np.float64)
        return x[inside], y[inside], x[~inside], y[~inside]
    with ZipFile(BytesIO(raw)) as archive:
        if task == "dota":
            return (*_dota(archive, "dota2Train.csv"), *_dota(archive, "dota2Test.csv"))
        x, y, cols = _aps(archive, "aps_failure_training_set.csv")
        test, yt, test_cols = _aps(archive, "aps_failure_test_set.csv")
        if cols != test_cols:
            raise ValueError("Different APS columns")
        return x, y, test, yt


def _fill(x, test, tr):
    # Only tr determines the missing codes. Refuse collisions rather than
    # adjusting the codes to validation or test values.
    low = np.nanmin(x[tr], axis=0)
    codes = low - 1.
    if not np.isfinite(codes).all() or not (codes < low).all():
        raise ValueError("Missing or unusable APS training minima")
    for a in (x, test):
        if (a == codes).any():
            raise ValueError("An observed APS value coincides with a missing code")
        np.copyto(a, codes, where=np.isnan(a))


def _profiles(a):
    # Equal normalized rows hash equally. Requiring all hashes to be
    # different makes a collision a reason to stop, never to accept a leak.
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite features")
    a[a == 0.] = 0.  # canonical signed zero
    return pd.util.hash_pandas_object(pd.DataFrame(a), index=False).to_numpy()


def load(task, seed):
    """Return (x, y, test, yt, tr, va, groups) plus a JSON-ready audit record."""
    if task not in TASKS or not isinstance(seed, (int, np.integer)) or seed not in SEEDS:
        raise ValueError("Unknown 233 task or seed")
    seed = int(seed)
    x, y, test, yt = _read(task)
    n, m, p, a, b = _SIZE[task]
    if (x.shape != (n, p) or test.shape != (m, p) or y.shape != (n,) or yt.shape != (m,)
            or np.isnan(x).sum() != a or np.isnan(test).sum() != b):
        raise ValueError(f"{task} unexpected sample size, fields or missing counts")
    tr, va = train_test_split(np.arange(n, dtype=np.int64), test_size=.2, stratify=y,
                              random_state=seed)
    tr, va = np.sort(tr), np.sort(va)
    if (not np.array_equal(np.sort(np.r_[tr, va]), np.arange(n)) or
            any(set(np.unique(u)) != {0, 1} for u in (y[tr], y[va], yt))):
        raise ValueError("Invalid inner partition or classes")
    if task == "scania":
        _fill(x, test, tr)
    perm = np.random.default_rng(TEST_SEED).permutation(m).astype(np.int64)
    test, yt = test[perm], yt[perm]
    groups = np.arange(p, dtype=np.int64)
    data = tuple(map(np.ascontiguousarray, (x, y, test, yt, tr, va, groups)))
    # All rows must remain distinct, including across the two inner parts.
    left, right = _profiles(data[0]), _profiles(data[2])
    if len(np.unique(np.r_[left, right])) != n + m:
        raise ValueError("Duplicate or overlapping profiles")
    summary = dict(task=task, seed=seed, n_train=n, n_test=m, features=p, groups=p,
                   n_inner=len(tr), n_valid=len(va), train_positive=int(y.sum()),
                   test_positive=int(yt.sum()), inner_positive=int(y[tr].sum()),
                   valid_positive=int(y[va].sum()), missing_train=a, missing_test=b,
                   profiles_train=n, profiles_test=m, overlap=0, source_sha256=SOURCES[task][1],
                   data_hash=digest(*data[:4]), split_hash=digest(tr, va),
                   test_order_hash=digest(perm), groups_hash=digest(groups))
    return data, summary
