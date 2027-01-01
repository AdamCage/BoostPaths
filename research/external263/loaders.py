"""Read nine local sources. The caller checks file hashes and merges equal X profiles."""
from __future__ import annotations

from collections import defaultdict
from io import BytesIO
from pathlib import Path
import shutil
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd


def _calendar(x, date, cats, y):
    day = date.dt.dayofyear.to_numpy(dtype=np.int64)
    if not date.dt.year.eq(2024).all():
        raise ValueError("Expected Toronto calendar year 2024")
    x["day_of_year"] = day
    x["weekday"] = date.dt.weekday
    roles = np.maximum(0, date.dt.quarter.to_numpy() - 2)
    return x, y, [*cats, "weekday"], [day], roles


def _ttc(root):
    raw = pd.read_excel(root / "ttc-subway-delay-data-2024.xlsx", sheet_name="Subway")
    keys = ["Date", "Time", "Station", "Line"]
    f = raw.groupby(keys, dropna=False, sort=True)["Min Delay"].max().reset_index()
    cats = ["Station", "Line"]
    x = f[cats].copy()
    time = pd.to_datetime(f.Time, format="%H:%M")
    x["minute_of_day"] = time.dt.hour * 60 + time.dt.minute
    return _calendar(x, f.Date, cats, f["Min Delay"] > 0)


def _shelter(root):
    f = pd.read_csv(root / "shelter.csv")
    if f.duplicated(["PROGRAM_ID", "OCCUPANCY_DATE"]).any():
        raise ValueError("Duplicate program-day")
    if not (f.UNOCCUPIED_BEDS.isna() ^ f.UNOCCUPIED_ROOMS.isna()).all():
        raise ValueError("Expected exactly one measure of residual capacity")
    y = f.UNOCCUPIED_BEDS.fillna(f.UNOCCUPIED_ROOMS) <= 0
    cats = ["ORGANIZATION_NAME", "LOCATION_NAME", "SECTOR", "PROGRAM_MODEL",
            "OVERNIGHT_SERVICE_TYPE", "PROGRAM_AREA", "CAPACITY_TYPE"]
    dates = pd.to_datetime(f.OCCUPANCY_DATE, format="%Y-%m-%d")
    return _calendar(f[cats].copy(), dates, cats, y)


def _gas(root):
    values, labels, batches = [], [], []
    expected = [str(i).encode("ascii") for i in range(1, 129)]
    with ZipFile(root / "gas.zip") as z:
        for batch in range(1, 11):
            with z.open(f"Dataset/batch{batch}.dat") as src:
                for line in src:
                    label, *tokens = line.split()
                    ids, row = zip(*(token.split(b":") for token in tokens))
                    if list(ids) != expected:
                        raise ValueError("Unexpected gas sensor feature indices")
                    values.append(list(map(float, row)))
                    labels.append(label == b"1")
                    batches.append(batch)
    x = pd.DataFrame(values, columns=[f"sensor_{j:03d}" for j in range(1, 129)])
    roles = np.digitize(batches, [7, 9])
    return x, labels, [], [np.asarray(batches)], roles


_ICU_FIELDS = (
    "Age", "Gender", "Height", "ICUType", "Weight", "HR", "SysABP", "DiasABP",
    "MAP", "NISysABP", "NIDiasABP", "NIMAP", "RespRate", "SaO2", "Temp",
    "GCS", "Glucose", "BUN", "Creatinine", "K", "Na", "HCT", "WBC", "PaO2",
    "PaCO2", "pH",
)


def _icu(root):
    f = pd.read_csv(root / "raw-icu_label.txt", usecols=["RecordID", "In-hospital_death"])
    fields = set(_ICU_FIELDS)
    features = {}
    with ZipFile(root / "raw-icu_a.zip") as z:
        for name in z.namelist():
            if not name.endswith(".txt"):
                continue
            key = int(Path(name).stem)
            col = defaultdict(list)
            record = None
            for line in z.read(name).decode().splitlines()[1:]:
                _, column, value = line.split(",")
                if column == "RecordID":
                    record = int(value)
                elif column in fields:
                    number = float(value)
                    if number != -1:
                        col[column].append(number)
            if record != key or key in features:
                raise ValueError("Mismatched or repeated ICU record")
            features[key] = {k: median(v) for k, v in col.items()}
    if not f.RecordID.is_unique or set(f.RecordID) != set(features):
        raise ValueError("ICU labels and measurements must join one-to-one")
    x = pd.DataFrame([features[k] for k in f.RecordID], columns=_ICU_FIELDS)
    return x, f["In-hospital_death"], ["Gender", "ICUType"], [f.RecordID], None


def _circor(root):
    f = pd.read_csv(root / "raw-circor.csv")
    links = f.set_index("Patient ID")["Additional ID"].dropna()
    if not f["Patient ID"].is_unique or any(links.get(b) != a for a, b in links.items()):
        raise ValueError("Expected reciprocal CirCor visit links")
    group = f[["Patient ID", "Additional ID"]].min(axis=1).astype(np.int64)
    x = f[["Age", "Sex", "Height", "Weight", "Pregnancy status"]]
    return x, f.Outcome == "Abnormal", ["Age", "Sex", "Pregnancy status"], [group], None


def _parkinson(root):
    exe = shutil.which("7z") or shutil.which("7zz") or "C:/Program Files/7-Zip/7z.exe"
    # 7-Zip needs random access to RAR. Only the compressed member touches disk.
    with ZipFile(root / "parkinson.zip") as z, TemporaryDirectory(dir=root) as tmp:
        rar = Path(tmp) / "pd_speech_features.rar"
        rar.write_bytes(z.read(rar.name))
        csv = subprocess.check_output([exe, "e", "-so", str(rar), "*.csv"])
    f = pd.read_csv(BytesIO(csv), skiprows=1)
    x = f.drop(columns=["id", "class", "gender"])
    return x, f["class"], [], [f.id], None


def _mice(root):
    f = pd.read_csv(root / "mice.csv")
    animal = f.MouseID.str.extract(r"^(.+)_[0-9]+$", expand=False)
    if animal.isna().any():
        raise ValueError("Malformed mouse identifiers")
    return f.iloc[:, 1:78], f.Genotype == "Ts65Dn", [], [animal], None


def _musk(root):
    f = pd.read_csv(root / "musk.csv")
    return f.iloc[:, 2:-1], f["class"], [], [f.molecule_name], None


def _trans(root):
    f = pd.read_csv(root / "trans.csv", encoding="latin-1")
    f = f.loc[f.Success != "None stated"].reset_index(drop=True)
    cats = ["Taxonomy", "Continent", "Country", "Land ownership", "Site Land Type",
            "Translocation Type", "Captive/wild/rehab"]
    keys = []
    for field in ("Scientific name", "Site name"):
        s = f[field].str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
        codes, _ = pd.factorize(s.mask(s == ""), sort=False)
        missing = codes < 0
        # A blank is unrelated to every other row, including other blanks.
        codes[missing] = len(f) + np.flatnonzero(missing)
        keys.append(codes)
    y = f.Success.isin(["Successful", "Highly successful"])
    return f[cats], y, cats, keys, None


_READ = {"ttc": _ttc, "shelter": _shelter, "gas": _gas, "icu": _icu,
         "circor": _circor, "parkinson": _parkinson, "mice": _mice,
         "musk": _musk, "trans": _trans}


def load(task, root):
    """Return X, y, categorical names, linkage keys, time roles and natural units.

    Link equal keys independently within each array, then take transitive closure
    together with exact raw profiles. Time roles are 0 (train), 1 (valid), 2 (test).
    """
    x, y, cats, keys, roles = _READ[task](Path(root))
    x = x.reset_index(drop=True)
    y = np.asarray(y, dtype=np.int64)
    groups = [np.asarray(key) for key in keys]
    if roles is not None:
        roles = np.asarray(roles, dtype=np.int64)
    if not x.columns.is_unique or not set(cats).issubset(x.columns):
        raise ValueError("Invalid feature schema")
    if y.shape != (len(x),) or set(y) != {0, 1}:
        raise ValueError("Invalid binary targets")
    if any(key.shape != y.shape or pd.isna(key).any() for key in groups):
        raise ValueError("Invalid grouping keys")
    if roles is not None and (roles.shape != y.shape or set(roles) != {0, 1, 2}):
        raise ValueError("Invalid chronology")
    if task in ("gas", "ttc", "shelter"):
        units = groups[0].astype(np.int64)
        if task == "gas":
            # Batch sets the chronology, but a measurement is a separate profile.
            groups = [np.arange(len(x), dtype=np.int64)]
    elif task in ("icu", "trans"):
        units = np.arange(len(x), dtype=np.int64)
    else:
        units = pd.factorize(groups[0], sort=False)[0].astype(np.int64)
    return x, y, cats, groups, roles, units
