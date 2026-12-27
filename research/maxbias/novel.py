"""Twelve public UCI sources for 061. Independent of fitted models and split seeds.

Only reviewed source bytes are accepted. See novel.md and novel_sources.json.
"""
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
from boostpaths.development_registry import blocked_families, read

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / "outputs" / "maxbias-uci"
MANIFEST = HERE / "novel_sources.json"
SPECS = {
    # UCI ID -> task name, target column, excluded columns, positive class rule
    1: ("abalone", "Rings", (), lambda v: int(v) >= 10),
    12: ("balance", "class", (), lambda v: v == "L"),
    14: ("ljubljana", "Class", (), lambda v: v == "recurrence-events"),
    30: ("cmc", "contraceptive_method", (), lambda v: v == "1"),
    33: ("dermatology", "class", (), lambda v: v == "1"),
    42: ("glass", "Type_of_glass", ("Id_number",), lambda v: v == "1"),
    80: ("optdigits", "class", (), lambda v: int(v) % 2 == 1),
    165: ("concrete", "Concrete compressive strength", (), lambda v: float(v) >= 30.),
    292: ("wholesale", "Channel", ("Region",), lambda v: v == "2"),
    320: ("student", "G3", ("G1", "G2"), lambda v: int(v) < 10),
    602: ("drybean", "Class", (), lambda v: v == "DERMASON"),
    850: ("raisin", "Class", (), lambda v: v == "Besni"),
}

# Static category dictionaries. The UCI 14 CSV includes date-like category tokens.
CATEGORICAL = {
    1: {"Sex": "F I M"},
    14: {
        "age": "20-29 30-39 40-49 50-59 60-69 70-79",
        "menopause": "ge40 lt40 premeno",
        "tumor-size": "0-4 9-May 14-Oct 15-19 20-24 25-29 30-34 35-39 40-44 45-49 50-54",
        "inv-nodes": "0-2 5-Mar 8-Jun 11-Sep 14-Dec 15-17 24-26",
        "node-caps": "no yes", "deg-malig": "1 2 3", "breast": "left right",
        "breast-quad": "central left_low left_up right_low right_up", "irradiat": "no yes",
    },
    30: {"husband_occupation": "1 2 3 4"},
    320: {
        "school": "GP MS", "sex": "F M", "address": "R U", "famsize": "GT3 LE3",
        "Pstatus": "A T", "Mjob": "at_home health other services teacher",
        "Fjob": "at_home health other services teacher", "reason": "course home other reputation",
        "guardian": "father mother other",
        **{v: "no yes" for v in ("schoolsup", "famsup", "paid", "activities", "nursery",
                                "higher", "internet", "romantic")},
    },
}


def _bytes(i, expected):
    path = CACHE / f"{i}.csv"
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(f"https://archive.ics.uci.edu/static/public/{i}/data.csv", timeout=90) as r:
            raw = r.read()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"UCI {i} raw digest mismatch")
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=CACHE, delete=False) as tmp:
            tmp.write(raw)
        Path(tmp.name).replace(path)
    return raw


def _prepare(i, raw):
    name, response, drop, positive = SPECS[i]
    table = csv.reader(io.StringIO(raw.decode("utf-8-sig")))
    header = next(table)
    rows = np.array(list(table), dtype=object)
    if rows.shape[1] != len(header) or len(set(header)) != len(header):
        raise ValueError(f"UCI {i} schema mismatch")
    selected = ~np.isin(rows, ("", "?", "NaN", "nan")).any(axis=1)
    clean = rows[selected]
    y = np.fromiter((positive(v) for v in clean[:, header.index(response)]), dtype=np.int64)
    cols = []
    for j,key in enumerate(header):
        if key == response or key in drop:
            continue
        a = clean[:,j]
        spec = CATEGORICAL.get(i, {}).get(key)
        if spec is None:
            cols.append(a.astype(np.float64))
        else:
            codes = a[:,None] == spec.split()
            if not codes.any(axis=1).all():
                raise ValueError(f"UCI {i} unknown category in {key}")
            cols.append(codes[:,1:] if codes.shape[1] == 2 else codes)
    x = np.column_stack(cols).astype(np.float64)
    if x.shape[1] > 64 or not np.isfinite(x).all():
        raise ValueError(f"UCI {i} invalid features")
    _, first, inverse = np.unique(x, axis=0, return_index=True, return_inverse=True)
    # First occurrence depends only on X and input order. Conflicts are counted for audit.
    conflicts = len(np.unique(inverse[y != y[first[inverse]]]))
    keep = np.sort(first)
    if len(keep) > 3000:
        keep = np.sort(np.random.default_rng([61031,i]).choice(keep,3000,replace=False))
    x, y = x[keep], y[keep]
    if len(y) < 200 or not np.array_equal(np.unique(y), [0,1]):
        raise ValueError(f"UCI {i} unsupported task")
    matrix = sha256(x.astype("<f8").tobytes()+y.astype("i1").tobytes()).hexdigest()
    stats = dict(raw_rows=len(rows),complete=len(clean),unique=len(first),
                 conflicting_groups=conflicts,n=len(y),p=x.shape[1],positive=int(y.sum()),
                 prepared_sha256=matrix)
    return (name,x,y),stats


def panels():
    """Return a fixed ordered list of (task, float64 X, int64 y). No model fits."""
    registry = read()
    docs = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if [d["id"] for d in docs] != list(SPECS):
        raise ValueError("Unexpected UCI source list")
    result = []
    for d in docs:
        i = d["id"]
        overlap = blocked_families(registry,f"uci-{i}",d["doi"],d["title"],d["task"],
                                   d["sha256"],d["stats"]["prepared_sha256"])
        if overlap:
            raise ValueError(f"Development source match {overlap}")
        item,stats = _prepare(i,_bytes(i,d["sha256"]))
        if item[0] != d["task"] or stats != d["stats"]:
            raise ValueError(f"UCI {i} prepared digest or metadata mismatch")
        result.append(item)
    return result


if __name__ == "__main__":
    for task, x, y in panels():
        print(task, x.shape, int(y.sum()), "all_columns_binary",
              all(np.unique(col).size <= 2 for col in x.T))
