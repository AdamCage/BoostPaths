"""Pinned public cohorts, loaded from the project root without network access."""

import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from .public import _load as _german

DATASETS = ("german", "banknote", "wine", "bank")
_FILES = {
    "banknote": ("data_banknote_authentication.txt",
                 "d0539aaed2139ba7a587b3e34fb345ce503ff7d5d33dbf9912d8e195ce425cb9"),
    "wine": ("winequality-red.csv",
             "4a402cf041b025d4566d954c3b9ba8635a3a8a01e039005d97d6a710278cf05e"),
    "bank": ("bank.csv",
             "dc8d576e9bda0f41ee891251bd84bab9a39ce576cba715aac08adc2374a01fde"),
}

# Fixed codebook for the older bank.zip/bank.csv schema, not bank-additional.
_LEVELS = {
    "job": ("admin.", "blue-collar", "entrepreneur", "housemaid", "management",
            "retired", "self-employed", "services", "student", "technician",
            "unemployed", "unknown"),
    "marital": ("divorced", "married", "single"),
    "education": ("primary", "secondary", "tertiary", "unknown"),
    "contact": ("cellular", "telephone", "unknown"),
    "month": ("jan", "feb", "mar", "apr", "may", "jun",
              "jul", "aug", "sep", "oct", "nov", "dec"),
    "poutcome": ("failure", "other", "success", "unknown"),
}


def _bank(raw: bytes) -> tuple[np.ndarray, np.ndarray]:
    records = list(csv.DictReader(io.StringIO(raw.decode("ascii")), delimiter=";"))
    numeric = ("age", "balance", "day", "campaign", "pdays", "previous")
    columns = [np.array([[float(r[key]) for key in numeric] for r in records])]
    binary = {"yes": 1, "no": 0}
    for key in ("default", "housing", "loan"):
        columns.append(np.array([binary[r[key]] for r in records]))
    for key, levels in _LEVELS.items():
        indicators = np.array([r[key] for r in records])[:, None] == levels
        if not indicators.any(axis=1).all():
            raise ValueError(f"Unknown code in {key}")
        columns.append(indicators)
    return np.column_stack(columns), np.array([binary[r["y"]] for r in records])


def load(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Return one row per distinct X, preserving first occurrence and file order."""
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset: {name}")
    if name == "german":
        config = json.loads(Path("experiments/003.json").read_text(encoding="utf-8"))
        X, y, _ = _german(config)
    else:
        filename, expected = _FILES[name]
        raw = (Path("data/public/transfer") / filename).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256 for {filename}")
        if name == "bank":
            X, y = _bank(raw)
        elif name == "banknote":
            table = np.loadtxt(io.BytesIO(raw), delimiter=",")
            X, y = table[:, :-1], table[:, -1]
        else:
            table = np.loadtxt(io.BytesIO(raw), delimiter=";", skiprows=1)
            X, y = table[:, :-1], table[:, -1] >= 6
    if not np.isfinite(X).all() or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError(f"Expected finite features and binary labels in {name}")
    first = np.sort(np.unique(X, return_index=True, axis=0)[1])
    return X[first], y[first].astype(np.int8)
