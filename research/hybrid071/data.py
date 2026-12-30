"""Rebuild the public 071 panel. See sources.md for source and split definitions."""

import hashlib
import io
from pathlib import Path
import tempfile
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

from boostpaths import holdout_data, random_sources


_FAMILIAR = (
    "wdbc", "spam", "magic", "pulsar", "rice", "taiwan", "adult",
    "approval", "ionosphere", "mammography", "liver", "phishing", "retinopathy",
    "shoppers", "churn", "ctg", "hcv", "dropout", "glioma", "wine",
)
_FIXED = ("estate", "pendigits", "landsat", "occupancy", "seoul", "news", "covertype")
_EXTERNAL = ("absence", "power", "supercon", "readmit", "cdc", *_FIXED)
_CACHE = Path("outputs/hybrid071/data")
_UCI = {
    "wine": (186, "428bd8df7313b159988405ae5e3be6d363993d73f7ffc2adedfdc1d496508191"),
    "absence": (445, "a9db81e36063ea227cb321b7dfc41644f05de496a006dbe5256a4c41da43f619"),
    "power": (294, "3c1fc11025f8424f8d95802d8b7086dffd3f73a552c6dcab3d973620986194b2"),
    "supercon": (464, "0b50992b735f313b9c5f104d58562b676e58318b771ab48e08a9563a942091d4"),
    "readmit": (296, "f792c388d9b470aac4fbf21c39b176534d55a116e7626881c30bbe7ab0341422"),
    "cdc": (891, "9f71fda9d4ae5f4878c99b9233b6a16accfa9a17c194116a6b78100540934964"),
    "estate": (477, "0730a5687ec285a3c2f9921a808855bd1bde21fc53e6377561cbdce2dda9cbb1"),
    "pendigits": (81, "3a3043879657816e18af4bc0822cb89aff03b30988511590e2c05454ce092656"),
    "landsat": (146, "a121454cbcc631ace2b0581b10336c2d553aa7689632e653934374a759bef443"),
    "occupancy": (357, "3648f2aa7026c24b1fcf69f463a696898a37949046aabf2db4e263e2769b9530"),
    "seoul": (560, "e392e3be042e7c0e58b48329a777206acb7f3400da95ee7cf405da5eb99d283e"),
    "news": (332, "b66d9088632308cc27fa35af847650d174a5a50503987c4e511de94a99d1c218"),
    "covertype": (31, "a07902ee1c9d3231c6655f23e6f75a6797d0ba26a2359f533c2c0e65d05c9bd4"),
}


def tasks() -> list[str]:
    """All tasks. Use external_tasks() to separate the second stage."""
    return [*_FAMILIAR, *_EXTERNAL]


def external_tasks() -> list[str]:
    return list(_EXTERNAL)


def fixed_tasks() -> list[str]:
    """For these tasks, changing seed only shuffles rows inside each block."""
    return list(_FIXED)


def _read(name: str) -> pd.DataFrame:
    uci, digest = _UCI[name]
    path = _CACHE / f"{uci}.csv"
    if path.exists():
        blob = path.read_bytes()
    else:
        with urlopen(f"https://archive.ics.uci.edu/static/public/{uci}/data.csv", timeout=180) as resp:
            blob = resp.read()
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError(f"UCI {uci} SHA-256 mismatch")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            staged = Path(tmp) / path.name
            staged.write_bytes(blob)
            staged.replace(path)
    return pd.read_csv(io.BytesIO(blob), low_memory=False)


def _profile_keys(X: np.ndarray) -> np.ndarray:
    # Canonicalize signed zero before comparing full rows as byte strings.
    raw = np.ascontiguousarray(X, dtype="<f8")
    if np.any((raw == 0) & np.signbit(raw)):
        raw = raw.copy()
        raw[raw == 0] = 0.0
    return raw.view(np.dtype((np.void, raw.strides[0]))).ravel()


def _partition(keys: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Keep all rows in a group together, without inspecting y or dropping conflicts."""
    _, groups = np.unique(keys, return_inverse=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(int(groups.max()) + 1)
    test = order[groups] < (len(order) + 3) // 4
    return rng.permutation(np.flatnonzero(~test)), rng.permutation(np.flatnonzero(test))


def _familiar(name: str) -> tuple[np.ndarray, np.ndarray]:
    # Reuse pinned, non-fitted encodings before the 028/033 size caps.
    if name in holdout_data.TASKS:
        raw = holdout_data._download(holdout_data._SOURCES[name])
        return holdout_data._encoded(name, raw)
    if name in random_sources.TASKS:
        raw = random_sources._download(random_sources._SOURCES[name])
        X, y, groups = random_sources._encoded(name, raw)
        if groups:
            raise ValueError(f"Task {name} requires additional group handling")
        return X, y
    if name == "wine":
        df = _read(name)
        y = df.pop("quality") >= 6
        df["color"] = df["color"].eq("red")
        return df.to_numpy(dtype=np.float64), y.to_numpy(dtype=np.int8)
    raise ValueError(f"Unknown task: {name}")


def _fixed(name: str, df: pd.DataFrame):
    """Return post-exclusion features and target, and a predeclared test mask."""
    if name == "covertype":
        test = df["Wilderness_Area1"] == 1
        y = df.pop("Cover_Type") == 2
        df = df.drop(columns=df.filter(like="Wilderness_Area").columns)
    elif name == "pendigits":
        test = df.index >= 7494
        y = df.pop("Class") % 2 == 1
    elif name == "landsat":
        test = df.index >= 4435
        y = df.pop("class") == 1
    elif name == "occupancy":
        # UCI CSV contains two inline headers when concatenating source files.
        df = df.loc[df["id"] != "date"].copy()
        date = pd.to_datetime(df.pop("date")).dt.normalize()
        # Leave one full day between train and test.
        df = df.loc[date != "2015-02-14"].copy()
        test = date.loc[df.index] >= "2015-02-15"
        df.pop("id")
        y = df.pop("Occupancy") == 1
    elif name == "seoul":
        df = df.loc[df["Functioning Day"] == "Yes"].copy()
        df = df.drop(columns=["Functioning Day", "Seasons"])
        date = pd.to_datetime(df.pop("Date"), format="%d/%m/%Y")
        test = date >= "2018-09-01"
        df["Holiday"] = df["Holiday"] == "Holiday"
        df["weekend"] = date.dt.weekday >= 5
        y = df.pop("Rented Bike Count") >= 500
    elif name == "news":
        df.columns = df.columns.str.strip()
        test = df.pop("timedelta") <= 180
        # Related stories and keyword popularity can carry label or look-ahead information.
        df = df.drop(columns=["url", *df.filter(regex="^(kw_|self_reference_|LDA_)").columns])
        y = df.pop("shares") >= 1500
    elif name == "estate":
        df.pop("No")
        future = df.pop("X1 transaction date") >= 2013.417
        sites = _profile_keys(df[["X5 latitude", "X6 longitude"]].to_numpy())
        df = df.loc[~future | ~np.isin(sites, sites[~future])]
        test = future.loc[df.index]
        y = df.pop("Y house price of unit area") >= 40
    else:
        raise ValueError(f"Unknown fixed task: {name}")
    return df.to_numpy(dtype=np.float64), y.to_numpy(dtype=np.int8), np.asarray(test)


def _readmission(df: pd.DataFrame, seed: int):
    # Exclude deaths and hospice discharges per the source's IDS_mapping.csv.
    df = df.loc[~df.discharge_disposition_id.isin([11, 13, 14, 19, 20, 21])]
    train, test = _partition(df.patient_nbr.to_numpy(), seed)
    numeric = [
        "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
        "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
    ]
    nominal = [
        "age", "gender", "race", "admission_type_id", "admission_source_id",
        "discharge_disposition_id", "max_glu_serum", "A1Cresult", "metformin", "insulin",
        "change", "diabetesMed",
    ]
    categorical = df[nominal].astype("string").fillna("?").to_numpy(dtype=str)
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoder.fit(categorical[train])
    X = np.column_stack((df[numeric].to_numpy(), encoder.transform(categorical)))
    y = (df.readmitted == "<30").to_numpy(dtype=np.int8)
    return X, y, train, test


def _external(name: str, seed: int):
    df = _read(name)
    if name in _FIXED:
        X, y, mask = _fixed(name, df)
        rng = np.random.default_rng(seed)
        train = rng.permutation(np.flatnonzero(~mask))
        test = rng.permutation(np.flatnonzero(mask))
    elif name == "readmit":
        X, y, train, test = _readmission(df, seed)
    else:
        if name == "absence":
            groups = df.pop("ID").to_numpy()
            df = df.drop(columns=["Reason for absence", "Disciplinary failure"])
            y = df.pop("Absenteeism time in hours") >= 8
        elif name == "supercon":
            # Proxy for the element set independent of stoichiometric proportions.
            groups = _profile_keys(df.filter(regex="^(number_of_elements|mean_)").to_numpy())
            y = df.pop("critical_temp") >= 77
        elif name == "power":
            y = df.pop("PE") >= 450
            groups = _profile_keys(df.to_numpy())
        elif name == "cdc":
            df.pop("ID")
            y = df.pop("Diabetes_binary") == 1
            groups = _profile_keys(df.to_numpy())
        else:
            raise ValueError(f"Unknown external task: {name}")
        train, test = _partition(groups, seed)
        X, y = df.to_numpy(dtype=np.float64), y.to_numpy(dtype=np.int8)

    # A group or time block may share an exact feature profile with a different
    # group. Never modify training membership using the contents of the test set.
    if name in (*_FIXED, "readmit", "absence"):
        keys = _profile_keys(X)
        test = test[~np.isin(keys[test], keys[train])]
    return X, y, train, test


def load_split(name: str, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return finite float64 X_train, int8 y_train, float64 X_test, int8 y_test."""
    if name not in tasks():
        raise ValueError(f"Unknown 071 task: {name}")
    if name in _EXTERNAL:
        X, y, train, test = _external(name, seed)
    else:
        X, y = _familiar(name)
        train, test = _partition(_profile_keys(X), seed)
    if not np.isfinite(X).all() or any(set(y[i]) != {0, 1} for i in (train, test)):
        raise ValueError(f"Invalid features or classes for {name} seed {seed}")
    return X[train], y[train], X[test], y[test]
