"""Pinned development-independent UCI tasks for 028. See research/holdout-sources.md."""

import csv
import hashlib
import io
from pathlib import Path
import tempfile
from typing import NamedTuple
from urllib.request import urlopen

import numpy as np


class _Source(NamedTuple):
    uci_id: int
    target: str
    negative: str
    positive: str
    sha256: str


_CACHE = Path("outputs/holdout-data")
_SOURCES = {
    "wdbc": _Source(
        17, "Diagnosis", "B", "M",
        "3487b754ff02c93cdc8a18afafe223961d9cfbfdb932e57483e52581042767d7",
    ),
    "approval": _Source(
        27, "A16", "-", "+",
        "fe592adc0045801c41c0cfe8fbb89537f909d149cc9b96f365ed043d17241488",
    ),
    "haberman": _Source(
        43, "survival_status", "1", "2",
        "448a55e3bc7437f32a90d9becf2afddd850bdc1fb66d77cb747f61d4b9fb4c13",
    ),
    "ionosphere": _Source(
        52, "Class", "b", "g",
        "04f2023ba4b9ff438d76d4d236762981795772d4f75f3bca1c8db0fcf26c83c1",
    ),
    "spam": _Source(
        94, "Class", "0", "1",
        "d86711ceadadd177f09ca816fffa79d82edf5007b585a836c112462e2c217c0d",
    ),
    "tictactoe": _Source(
        101, "class", "negative", "positive",
        "0b2ceb1c8cb0b062bc273e91f3130ba13dd8a7813b9728fc883e166ba4fbafb5",
    ),
    "votes": _Source(
        105, "Class", "democrat", "republican",
        "d065a84731217cc149d64fd09a2b0c0232f14916a3d6fd3f60b8313d1bbab1d8",
    ),
    "magic": _Source(
        159, "class", "h", "g",
        "a52d3a378e43df7b678c4c0b2f03a66a058bbfeb27c95ccd037a767e7d172984",
    ),
    "mammography": _Source(
        161, "Severity", "0", "1",
        "51b86255a47927b721e09f119630be746beb9fd3e729f9c3c86630382a03352f",
    ),
    "donation": _Source(
        176, "Donated_Blood", "0", "1",
        "386a3671dddb9427d43d12fcf7e1eaa34bd17e249679d0043c2a7c62f089790f",
    ),
    "liver": _Source(
        225, "Selector", "2", "1",
        "dbb065e6bf2b226b6d9c04f066ddc0b45173861dfb3a4df83f3710d3927ef5de",
    ),
    "thoracic": _Source(
        277, "Risk1Yr", "F", "T",
        "d7856924d2410ab479ae43f38dc62fe0e84d4e428625ceeeb6b269b9233500c9",
    ),
    "phishing": _Source(
        327, "result", "1", "-1",
        "35dd9aa6870643c292d68343d926869095292a7406d198305cae7435069b59c2",
    ),
    "retinopathy": _Source(
        329, "Class", "0", "1",
        "2636b73e6830e9d5f5967a286766b5d39f48a7bf40761e9621bcd5d79a2aa527",
    ),
    "taiwan": _Source(
        350, "Y", "0", "1",
        "45bcf4df62ff2e237a74eb155cabfb4bbbc171219a0637daef44fdad07503dd0",
    ),
    "pulsar": _Source(
        372, "class", "0", "1",
        "f2ad10d1da05ebd2fa6b4e610e314284e646d56663cc64b889506e3a1c59c814",
    ),
    "shoppers": _Source(
        468, "Revenue", "FALSE", "TRUE",
        "b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9",
    ),
    "failure": _Source(
        519, "death_event", "0", "1",
        "54349729933cffdde5c92068572a89761bb53df50cc28250b0915fd18066976c",
    ),
    "diabetes": _Source(
        529, "class", "Negative", "Positive",
        "f6bf14c5d2e939feccd78750da2542f131b78d80355ccf35f29554b1f03fcb97",
    ),
    "rice": _Source(
        545, "Class", "Osmancik", "Cammeo",
        "a0d9b19693f0bde9a59a6a6e886df0456008fab1c3a406178a76e7c4440e95b3",
    ),
    "churn": _Source(
        563, "Churn", "0", "1",
        "90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1",
    ),
    "thyroid": _Source(
        915, "Recurred", "No", "Yes",
        "a2c65f7c8fa0e78a65aa4946961aafd45218c92760d10375fe2c778045c97b44",
    ),
}
TASKS = tuple(_SOURCES)

# Explicit exclusions precede complete-case selection and deduplication.
_DROP = {
    "wdbc": {"ID"},
    "ionosphere": {"Attribute2"},  # constant
    "mammography": {"BI-RADS"},
    "donation": {"Monetary"},  # 250 times Frequency
    "phishing": {"statistical_report"},
    "retinopathy": {"pre_screening", "am_fm_classification"},
    "taiwan": {"ID"},
    "shoppers": {"PageValues", "OperatingSystems", "Browser", "Region", "TrafficType"},
    "failure": {"time"},
    "churn": {"Status", "Customer Value", "Age Group"},
    "thyroid": {"Response", "Risk"},
}
# No fitting of encoders on any split. For votes "NaN" is its own response.
_LEVELS = {
    "approval": {
        "A4": ("l", "u", "y", "t"),
        "A5": ("g", "gg", "p"),
        "A6": ("aa", "c", "cc", "d", "e", "ff", "i", "j", "k", "m", "q", "r", "w", "x"),
        "A7": ("bb", "dd", "ff", "h", "j", "n", "o", "v", "z"),
        "A13": ("g", "p", "s"),
    },
    "mammography": {"Shape": ("1", "2", "3", "4"), "Margin": ("1", "2", "3", "4", "5")},
    "thoracic": {
        "DGN": ("DGN1", "DGN2", "DGN3", "DGN4", "DGN5", "DGN6", "DGN8"),
        "PRE6": ("PRZ0", "PRZ1", "PRZ2"),
        "PRE14": ("OC11", "OC12", "OC13", "OC14"),
    },
    "taiwan": {"X3": ("0", "1", "2", "3", "4", "5", "6"), "X4": ("0", "1", "2", "3")},
    "shoppers": {
        "Month": ("Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"),
        "VisitorType": ("New_Visitor", "Other", "Returning_Visitor"),
    },
    "thyroid": {
        "Thyroid Function": ("Clinical Hyperthyroidism", "Clinical Hypothyroidism",
                             "Euthyroid", "Subclinical Hyperthyroidism", "Subclinical Hypothyroidism"),
        "Physical Examination": ("Diffuse goiter", "Multinodular goiter", "Normal",
                                 "Single nodular goiter-left", "Single nodular goiter-right"),
        "Adenopathy": ("Bilateral", "Extensive", "Left", "No", "Posterior", "Right"),
        "Pathology": ("Follicular", "Hurthel cell", "Micropapillary", "Papillary"),
        "T": ("T1a", "T1b", "T2", "T3a", "T3b", "T4a", "T4b"),
        "N": ("N0", "N1a", "N1b"),
        "Stage": ("I", "II", "III", "IVA", "IVB"),
    },
}
_ALL_COLUMNS = {"votes": ("n", "y", "NaN"), "tictactoe": ("b", "o", "x")}
_BINARY = {
    "a": 0, "b": 1, "f": 0, "t": 1, "F": 0, "T": 1, "FALSE": 0, "TRUE": 1,
    "No": 0, "Yes": 1, "Female": 0, "Male": 1, "M": 1, "M0": 0, "M1": 1,
    "Uni-Focal": 0, "Multi-Focal": 1,
}


def _download(source: _Source) -> bytes:
    """Only store a validated download, including when multiple workers start together."""
    path = _CACHE / f"{source.uci_id}.csv"
    cached = path.is_file()
    if cached:
        raw = path.read_bytes()
    else:
        url = f"https://archive.ics.uci.edu/static/public/{source.uci_id}/data.csv"
        with urlopen(url, timeout=60) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != source.sha256:
        raise ValueError(f"Unexpected SHA-256 for UCI {source.uci_id} ({path})")
    if not cached:
        _CACHE.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=_CACHE) as tmp:
            part = Path(tmp) / path.name
            part.write_bytes(raw)
            if not path.exists():
                part.replace(path)
    return raw


def _column(name: str, key: str, values: np.ndarray) -> np.ndarray:
    levels = _LEVELS.get(name, {}).get(key, _ALL_COLUMNS.get(name))
    if levels is not None:
        indicators = values[:, None] == levels
        if not indicators.any(axis=1).all():
            raise ValueError(f"Unknown code in {name}.{key}")
        return indicators
    return np.array([_BINARY.get(value, value) for value in values], dtype=np.float64)


def _encoded(name: str, raw: bytes) -> tuple[np.ndarray, np.ndarray]:
    source = _SOURCES[name]
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig")))
    header = next(reader)
    rows = np.array(list(reader), dtype=object)
    if rows.ndim != 2 or rows.shape[1] != len(header) or header.count(source.target) != 1:
        raise ValueError(f"Bad schema in {name}")
    # Select by position. UCI 329 has two distinct fields both headed 'exudate3'.
    excluded = _DROP.get(name, set()) | {source.target}
    if not excluded.issubset(header):
        raise ValueError(f"Missing field in {name}")
    indices = [i for i, key in enumerate(header)
               if key not in excluded and (name != "spam" or key.startswith("word_freq_"))]
    if name != "votes":
        valid = ~np.isin(rows[:, indices], ("", "NaN", "?")).any(axis=1)
        rows = rows[valid]
    X = np.column_stack([_column(name, header[i], rows[:, i]) for i in indices]).astype(np.float64)
    if not np.isfinite(X).all():
        raise ValueError(f"Nonfinite features in {name}")
    target = rows[:, header.index(source.target)]
    if set(target) != {source.negative, source.positive}:
        raise ValueError(f"Bad target in {name}")
    return X, (target == source.positive).astype(np.int8)


def _unique_rows(name: str, raw: bytes) -> tuple[np.ndarray, np.ndarray]:
    X, y = _encoded(name, raw)
    first = np.sort(np.unique(X, return_index=True, axis=0)[1])
    return X[first], y[first]


def load_task(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Get one fixed binary task. First use downloads its UCI CSV into ignored outputs/."""
    if name not in _SOURCES:
        raise ValueError(f"Unknown holdout task: {name}")
    source = _SOURCES[name]
    X, y = _unique_rows(name, _download(source))
    rng = np.random.Generator(np.random.PCG64(280000 + source.uci_id))
    keep = rng.permutation(len(y))[:3000]
    if not (200 <= len(keep) and 1 <= X.shape[1] <= 50 and np.unique(y[keep]).size == 2):
        raise ValueError(f"Unexpected task dimensions or class count in {name}")
    return X[keep], y[keep]


def _verify_panel() -> None:
    """Audit the bytes of all 22 transformed tasks, without fitting any model."""
    digest = hashlib.sha256()
    print("task complete unique conflicts sample features positives")
    for task in TASKS:
        features, labels = load_task(task)
        digest.update(task.encode("ascii") + b"\x00")
        digest.update(features.astype("<f8").tobytes() + labels.tobytes())
        a, b = features[labels == 0], features[labels == 1]
        if (a.max(axis=0) < b.min(axis=0)).any() or (b.max(axis=0) < a.min(axis=0)).any():
            raise ValueError(f"Perfect single-threshold separation in {task}")
        X, y = _encoded(task, _download(_SOURCES[task]))
        profiles = [set(map(tuple, X[y == label])) for label in (0, 1)]
        unique = len(profiles[0] | profiles[1])
        conflicts = len(profiles[0] & profiles[1])
        print(task, len(y), unique, conflicts, *features.shape, int(labels.sum()))
    if digest.hexdigest() != "e7f8c889b2711fd54e9dd96731c439d97a8f3dacd2bd4dc56c72291b020736fc":
        raise ValueError(f"Unexpected transformed panel SHA-256: {digest.hexdigest()}")
    print("SHA-256", digest.hexdigest())


if __name__ == "__main__":
    _verify_panel()
