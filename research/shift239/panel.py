"""Published OpenML folds and complete image/region blocks. Offline loading only."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
TASKS = ("jannis", "fires", "trees")
SOURCES = {
    "jannis": ("outputs/validation078/43977.arff",
               "534e0d3cf995798d6639e8ec45e59b2e6a4d6978830e656f33d4ba1a6f23ac64"),
    "fires": ("outputs/holdout088/47150.arff",
              "dc2535afea5155ebd728c4b11fd3a974524fa8916ff424953c114d49322847c0"),
    "trees": ("outputs/holdout088/47151.arff",
              "91818c053177c5a2832db70f298aff1c8106b0e8644d6904a16cd3236e7cbce2"),
    "jannis_splits": ("outputs/shift239/362456.arff",
                      "2beef5a2f36185ab990f63cedf916c11ffbbfaac5c8642ba7793ada6c60fc2ad"),
}
BLOCKS = {"jannis": tuple(range(10)), "fires": (306, 326, 329, 395), "trees": ("NE", "NW", "S")}
_SIZE = {"jannis": (57580, 54), "fires": (1491, 46), "trees": (5956, 21)}
_LABELS = {"jannis": ("class", 0, 1), "fires": ("y", "no burn", "burned"),
           "trees": ("y", "Not tree", "Tree")}


def digest(*arrays):
    checksum = sha256()
    for a in arrays:
        checksum.update(str((a.shape, a.dtype.str)).encode())
        checksum.update(np.ascontiguousarray(a).view("u1"))
    return checksum.hexdigest()


def _read(source):
    """Parse only the dense ARFF layout of the registered, hash-checked files."""
    path, expected = SOURCES[source]
    raw = (ROOT / path).read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"{source} source SHA-256 mismatch")
    stream = BytesIO(raw)
    names = []
    for line in stream:
        token = line.strip().lower()
        if token.startswith(b"@attribute "):
            names.append(line.split()[1].decode("ascii").strip("'\""))
        if token == b"@data":
            break
    else:
        raise ValueError("Missing ARFF data section")
    frame = pd.read_csv(stream, header=None, na_values=["?"])
    if len(set(names)) != len(names) or len(names) != frame.shape[1]:
        raise ValueError("Invalid ARFF columns")
    frame.columns = names
    return frame


def _jannis(n):
    """Validate all TRAIN complements and exactly one TEST block per source row."""
    frame = _read("jannis_splits")
    k = len(BLOCKS["jannis"])
    if (list(frame) != ["type", "rowid", "repeat", "fold"] or len(frame) != k*n
            or any(frame[c].dtype.kind not in "iu" for c in ("rowid", "repeat", "fold"))
            or not (frame["repeat"] == 0).all() or not frame["type"].isin(["TRAIN", "TEST"]).all()):
        raise ValueError("Invalid Jannis split records")
    row, fold = (frame[c].to_numpy(dtype=np.int64) for c in ("rowid", "fold"))
    if (row.min() < 0 or row.max() >= n or fold.min() < 0 or fold.max() >= k
            or not (np.bincount(fold*n + row, minlength=k*n) == 1).all()):
        raise ValueError("Invalid or duplicated Jannis fold/rowid")
    test = (frame["type"] == "TEST").to_numpy()
    if (not (np.bincount(row[test], minlength=n) == 1).all()
            or not (np.bincount(fold[test], minlength=k) * k == n).all()):
        raise ValueError("Invalid Jannis TEST coverage")
    block = np.empty(n, np.int64)
    block[row[test]] = fold[test]
    return block


def _dataset(task):
    frame = _read(task)
    name, negative, positive = _LABELS[task]
    labels = frame.pop(name)
    if not labels.isin([negative, positive]).all():
        raise ValueError("Unexpected target code")
    y = (labels == positive).to_numpy(dtype=np.int64)
    if task == "jannis":
        blocks = _jannis(len(frame))
    else:
        blocks = frame.pop("image" if task == "fires" else "region3").to_numpy()
    if frame.shape != _SIZE[task] or not pd.Series(blocks).isin(BLOCKS[task]).all():
        raise ValueError("Unexpected dimensions or block labels")
    for b in BLOCKS[task]:
        if len(np.unique(y[blocks == b])) != 2:
            raise ValueError("Missing block or single-class block")
    x = np.array(frame, dtype=np.float64, order="C", copy=True)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite features")
    # Equal input profiles must not occur even within a block. Hash collisions
    # cause a rejection, never the acceptance of two equal profiles.
    x[x == 0.] = 0.
    profiles = pd.util.hash_pandas_object(pd.DataFrame(x), index=False).to_numpy()
    if len(np.unique(profiles)) != len(x):
        raise ValueError("Duplicate or overlapping profiles")
    return x, y, blocks


def load(task, fold):
    """Use one full test block and the next validation block, then refit on both train parts."""
    if (task not in TASKS or isinstance(fold, bool) or not isinstance(fold, (int, np.integer))
            or not 0 <= fold < len(BLOCKS[task])):
        raise ValueError("Unknown 239 task or fold")
    fold = int(fold)
    seed = 239011 + fold
    labels = BLOCKS[task]
    test_block, valid_block = labels[fold], labels[(fold + 1) % len(labels)]
    all_x, all_y, blocks = _dataset(task)
    # Original zero-based ARFF indices. Neither permutation uses the targets.
    train_ids = np.random.default_rng([seed, 0]).permutation(np.flatnonzero(blocks != test_block))
    test_ids = np.random.default_rng([seed, 1]).permutation(np.flatnonzero(blocks == test_block))
    train_ids, test_ids = (a.astype(np.int64, copy=False) for a in (train_ids, test_ids))
    valid = blocks[train_ids] == valid_block
    tr, va = (np.flatnonzero(a).astype(np.int64, copy=False) for a in (~valid, valid))
    x, y = all_x[train_ids], all_y[train_ids]
    test, yt = all_x[test_ids], all_y[test_ids]
    n, p = x.shape
    m = len(test)
    groups = np.arange(p, dtype=np.int64)
    data = tuple(map(np.ascontiguousarray, (x, y, test, yt, tr, va, groups)))
    meta = dict(task=task, seed=seed, fold=fold, test_block=test_block, valid_block=valid_block,
                n_train=n, n_test=m, features=p, groups=p, n_inner=len(tr), n_valid=len(va),
                train_positive=int(y.sum()), test_positive=int(yt.sum()),
                inner_positive=int(y[tr].sum()), valid_positive=int(y[va].sum()),
                missing_train=0, missing_test=0, profiles_train=n, profiles_test=m, overlap=0,
                source_sha256=SOURCES[task][1], data_hash=digest(*data[:4]), split_hash=digest(tr, va),
                train_order_hash=digest(train_ids), test_order_hash=digest(test_ids),
                groups_hash=digest(groups))
    return data, meta
