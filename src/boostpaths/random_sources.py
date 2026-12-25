"""Pinned UCI datasets for experiment 033. See research/random-sources.md."""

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
    negative: tuple[str, ...]
    positive: tuple[str, ...]
    sha256: str


_CACHE = Path("outputs/random-data")
_SOURCES = {
    "adult": _Source(
        2, "income", ("<=50K",), (">50K",),
        "26b38f8623766396e2ba0d1a235a283db8ed993cc32bf32fc8aab09708c3bdf2",
    ),
    "cars": _Source(
        19, "class", ("unacc",), ("acc", "good", "vgood"),
        "0023b86e0dd3502aaa0e4a610ef4d8aebbba7ff40f53fa7c2f0543c68bee5114",
    ),
    "chess": _Source(
        22, "outcome", ("nowin",), ("won",),
        "a324da057b4eefd5a42203531d7a90dba11c476fddea42e6cf7c2810a1e0c16b",
    ),
    "bands": _Source(
        32, "band type", ("noband",), ("band",),
        "558c79a515fb4a901a848ae34614acf1570aa60bddd4eb9e398165bf9a2b6cfe",
    ),
    "cleveland": _Source(
        45, "num", ("0",), ("1", "2", "3", "4"),
        "868cd646a53ffbc55611192bae7496911a163937c185710f6b8aa11549b88df1",
    ),
    "colic": _Source(
        47, "surgical_lesion", ("2",), ("1",),
        "7cad77c51181c532babb5c08db40dff35d3edb39797ea2f5291468a3e35d1efd",
    ),
    "mushroom": _Source(
        73, "poisonous", ("e",), ("p",),
        "3557ad6f2ffaca855d66d9a8165c6bfabd355cc51d89eac56bab55f0e38b3116",
    ),
    "spectf": _Source(
        96, "diagnosis", ("0",), ("1",),
        "4dd3afe8f35cc6b138153e9dff3c7e130a512de901adb92ecc4e7ab36c3d05e2",
    ),
    "sonar": _Source(
        151, "class", ("R",), ("M",),
        "1a0efd0f67d20d6f487ea01dcb9d87e5c67c510d9b1b5d249d357588b6293ae9",
    ),
    "ctg": _Source(
        193, "NSP", ("1",), ("2", "3"),
        "4648b5bf338d18f0c7e030a5d2cfb2018c831695cdb90129912cf00367c7d751",
    ),
    "vertebral": _Source(
        212, "class", ("Normal",), ("Hernia", "Spondylolisthesis"),
        "7b98e6802c824d4c20a97f86174ef47db9171875888775a3884245443f7432d5",
    ),
    "kidney": _Source(
        336, "class", ("notckd",), ("ckd",),
        "0eeea8d17f5ad8792d854999d6ddf1602ec4e116616f6ccdfdaef0ba8109e694",
    ),
    "grid": _Source(
        471, "stabf", ("stable",), ("unstable",),
        "ec7af733b64aa82d1254a1e97b0df2279319a94321112c7c519a551fb267ea6b",
    ),
    "hcv": _Source(
        571, "Category", ("0=Blood Donor", "0s=suspect Blood Donor"),
        ("1=Hepatitis", "2=Fibrosis", "3=Cirrhosis"),
        "a6ebd135c7870d083520fcb99a76d8477ae42700b72db374e3efbfd103dfbdfd",
    ),
    "maintenance": _Source(
        601, "Machine failure", ("0",), ("1",),
        "ffc3c28f35b1a1636eacd2bf46aca0ff5e795b4a8eb934309c5819079e9b5a18",
    ),
    "coupon": _Source(
        603, "Y", ("0",), ("1",),
        "b3af5ae57a45001cff924392805ee83b4a269a3ffdc032059fc439f9cf29c801",
    ),
    "dropout": _Source(
        697, "Target", ("Enrolled", "Graduate"), ("Dropout",),
        "a1b1a6531bbb93a5c7fdf0093b47172776652a4ffb12342fb79655c85b74801b",
    ),
    "auction": _Source(
        713, "verification.result", ("False",), ("True",),
        "031ed3ef598a4fb3c7a635ae8041371459bda56ac45dfa3d7b27def76d7e1254",
    ),
    "glioma": _Source(
        759, "Grade", ("0",), ("1",),
        "5d1ebd8485790b691744e756774bd00f810b545d0c754bfa42996c5e56d0ad25",
    ),
    "nhanes": _Source(
        887, "age_group", ("Adult",), ("Senior",),
        "a5e588ef5d015349b2656b2905cd2ac9603381643e188a5587a58cf5f972354d",
    ),
}
TASKS = tuple(_SOURCES)
NATIVE = tuple(k for k, s in _SOURCES.items() if len(s.negative) + len(s.positive) == 2)
DERIVED = tuple(k for k in TASKS if k not in NATIVE)
SYNTHETIC = ("cars", "chess", "mushroom", "grid", "maintenance", "auction")
PANEL_SHA256 = "d7d91d0fa71c7256b2e33238199949d196c9639e3797dc8bdc55f520afbb073f"

# Only retain the specified columns. Names in _DROP apply to the other tables.
_VISITS = ("Bar", "CoffeeHouse", "CarryAway", "RestaurantLessThan20", "Restaurant20To50")
_KEEP = {
    "adult": ("age", "workclass", "education-num", "marital-status", "occupation",
              "relationship", "sex", "hours-per-week"),
    "bands": ("paper type", "ink type", "press type", "viscosity", "caliper",
              "ink temperature", "humidity", "roughness", "press speed", "wax",
              "hardener", "current density", "anode space ratio", "chrome content"),
    "colic": ("age", "rectal_temperature", "pulse", "respiratory_rate",
              "packed_cell_volume", "total_protein"),
    "mushroom": ("cap-shape", "cap-surface", "cap-color", "bruises", "odor",
                 "gill-attachment", "gill-spacing", "gill-size", "gill-color",
                 "stalk-shape", "population", "habitat"),
    "kidney": ("age", "bp", "sg", "al", "su", "bgr", "bu", "sc", "hemo", "pcv", "wbcc", "rbcc"),
    "coupon": ("destination", "passenger", "weather", "temperature", "time", "coupon",
               "expiration", "gender", "age", "maritalStatus", "has_children", "education",
               "income", *_VISITS, "toCoupon_GEQ15min", "toCoupon_GEQ25min", "direction_same"),
    "dropout": ("Marital Status", "Application order", "Course", "Daytime/evening attendance",
                "Previous qualification (grade)", "Admission grade", "Displaced",
                "Educational special needs", "Gender", "Age at enrollment", "International"),
}
_DROP = {
    "cleveland": {"ca", "thal"},
    "ctg": {"CLASS"},
    "vertebral": {"degree_spondylolisthesis"},
    "grid": {"stab"},
    "hcv": {"ID"},
    "maintenance": {"UID", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"},
    "auction": {"verification.time"},
    "glioma": {"Case_ID"},
    "nhanes": {"SEQN", "RIDAGEYR"},
}
# At most one observation per key. Keys for a task operate independently.
_GROUPS = {
    "bands": (("cylinder number",), ("job number",)),
    "colic": (("hospital_number",),),
    "coupon": (("gender", "age", "maritalStatus", "has_children", "education",
                "occupation", "income", *_VISITS),),
}
# Nominal columns use one-hot coding. Two levels use one indicator.
_LEVELS = {
    "adult": {
        "workclass": ("Federal-gov", "Local-gov", "Never-worked", "Private", "Self-emp-inc",
                      "Self-emp-not-inc", "State-gov", "Without-pay"),
        "marital-status": ("Divorced", "Married-AF-spouse", "Married-civ-spouse",
                           "Married-spouse-absent", "Never-married", "Separated", "Widowed"),
        "occupation": ("Adm-clerical", "Armed-Forces", "Craft-repair", "Exec-managerial",
                       "Farming-fishing", "Handlers-cleaners", "Machine-op-inspct", "Other-service",
                       "Priv-house-serv", "Prof-specialty", "Protective-serv", "Sales",
                       "Tech-support", "Transport-moving"),
        "relationship": ("Husband", "Not-in-family", "Other-relative", "Own-child", "Unmarried", "Wife"),
        "sex": ("Female", "Male"),
    },
    "chess": {"dwipd": ("g", "l"), "katri": ("b", "n", "w"), "wtoeg": ("n", "t")},
    "bands": {
        "paper type": ("coated", "super", "uncoated"),
        "ink type": ("coated", "cover", "uncoated"),
        "press type": ("albert70", "motter70", "motter94", "woodhoe70"),
    },
    "cleveland": {"cp": ("1", "2", "3", "4"), "restecg": ("0", "1", "2"), "slope": ("1", "2", "3")},
    "colic": {"age": ("1", "9")},
    "mushroom": {
        "cap-shape": tuple("bcfksx"), "cap-surface": tuple("fgsy"),
        "cap-color": tuple("bcegnpruwy"), "bruises": ("f", "t"), "odor": tuple("acflmnpsy"),
        "gill-attachment": ("a", "f"), "gill-spacing": ("c", "w"), "gill-size": ("b", "n"),
        "gill-color": tuple("beghknopruwy"), "stalk-shape": ("e", "t"),
        "population": tuple("acnsvy"), "habitat": tuple("dglmpuw"),
    },
    "hcv": {"Sex": ("f", "m")},
    "maintenance": {"Type": ("H", "L", "M")},
    "coupon": {
        "destination": ("Home", "No Urgent Place", "Work"),
        "passenger": ("Alone", "Friend(s)", "Kid(s)", "Partner"),
        "weather": ("Rainy", "Snowy", "Sunny"),
        "time": ("10AM", "10PM", "2PM", "6PM", "7AM"),
        "coupon": ("Bar", "Carry out & Take away", "Coffee House", "Restaurant(20-50)", "Restaurant(<20)"),
        "expiration": ("1d", "2h"), "gender": ("Female", "Male"),
        "maritalStatus": ("Divorced", "Married partner", "Single", "Unmarried partner", "Widowed"),
        "education": ("Associates degree", "Bachelors degree", "Graduate degree (Masters or Doctorate)",
                      "High School Graduate", "Some High School", "Some college - no degree"),
    },
    "dropout": {
        "Marital Status": tuple("123456"),
        "Course": ("171", "33", "8014", "9003", "9070", "9085", "9119", "9130", "9147",
                   "9238", "9254", "9500", "9556", "9670", "9773", "9853", "9991"),
    },
    "auction": {"property.product": tuple("123456"), "property.winner": tuple("01234")},
    "glioma": {"Race": ("american indian or alaska native", "asian", "black or african american", "white")},
    "nhanes": {"PAQ605": ("1.0", "2.0", "7.0"), "DIQ010": ("1.0", "2.0", "3.0")},
}
_ORDERED = {
    "cars": {
        "buying": ("low", "med", "high", "vhigh"), "maint": ("low", "med", "high", "vhigh"),
        "doors": ("2", "3", "4", "5more"), "persons": ("2", "4", "more"),
        "lug_boot": ("small", "med", "big"), "safety": ("low", "med", "high"),
    },
    "coupon": {
        "age": ("below21", "21", "26", "31", "36", "41", "46", "50plus"),
        "income": ("Less than $12500", "$12500 - $24999", "$25000 - $37499", "$37500 - $49999",
                   "$50000 - $62499", "$62500 - $74999", "$75000 - $87499", "$87500 - $99999",
                   "$100000 or More"),
        **{v: ("never", "less1", "1~3", "4~8", "gt8") for v in _VISITS},
    },
}


def _download(source: _Source) -> bytes:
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


def _column(name, key, values):
    ordered = _ORDERED.get(name, {}).get(key)
    levels = ordered or _LEVELS.get(name, {}).get(key)
    if levels is None and name == "chess":
        levels = ("f", "t")
    if levels is None:
        return values.astype(np.float64)
    indicators = values[:, None] == levels
    if not indicators.any(axis=1).all():
        raise ValueError(f"Unknown code in {name}.{key}")
    if ordered or len(levels) == 2:
        return indicators.argmax(axis=1)
    return indicators


def _encoded(name: str, raw: bytes):
    source = _SOURCES[name]
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig")))
    header = next(reader)
    # The source header omits the final class name. Checked against kr-vs-kp.names.
    if name == "chess" and len(header) == 36 and header[-1] == "wtoeg":
        header.append("outcome")
    rows = np.array([[v.strip() for v in r] for r in reader
                     if r and (name != "bands" or len(r) == len(header))], dtype=object)
    if rows.ndim != 2 or rows.shape[1] != len(header) or len(set(header)) != len(header):
        raise ValueError(f"Bad schema in {name}")
    excluded = _DROP.get(name, set()) | {source.target}
    keys = _KEEP.get(name, tuple(k for k in header if k not in excluded))
    groups = _GROUPS.get(name, ())
    needed = set(keys).union(*groups)
    if needed & excluded or not (needed | excluded).issubset(header):
        raise ValueError(f"Invalid columns in {name}")
    valid = ~np.isin(rows[:, [header.index(k) for k in sorted(needed)]], ("", "?", "NaN")).any(axis=1)
    rows = rows[valid]
    if name == "bands":
        rows = np.array([[v.lower() for v in r] for r in rows], dtype=object)
    X = np.column_stack([_column(name, k, rows[:, header.index(k)]) for k in keys]).astype(np.float64)
    if not np.isfinite(X).all():
        raise ValueError(f"Nonfinite features in {name}")
    outcomes = rows[:, header.index(source.target)]
    if name == "adult":
        outcomes = np.array([v.removesuffix(".") for v in outcomes])
    if set(outcomes) != set(source.negative + source.positive):
        raise ValueError(f"Unexpected labels in {name}")
    y = np.isin(outcomes, source.positive).astype(np.int8)
    group_keys = [rows[:, [header.index(k) for k in group]] for group in groups]
    return X, y, group_keys


def _prepare(name: str, raw: bytes):
    X, y, groups = _encoded(name, raw)
    # Random priority independent of class, before collapsing repeated units or repeated X.
    rng = np.random.Generator(np.random.PCG64(320000 + _SOURCES[name].uci_id))
    order = rng.permutation(len(y))
    if groups:
        seen = [set() for _ in groups]
        keep = []
        for i in order:
            keys = [tuple(group[i]) for group in groups]
            if any(k in s for s, k in zip(seen, keys)):
                continue
            for s, k in zip(seen, keys):
                s.add(k)
            keep.append(i)
        order = np.array(keep, dtype=int)
    first = np.sort(np.unique(X[order], return_index=True, axis=0)[1])
    selected = order[first[:3000]]
    return X[selected], y[selected], (len(y), len(order), len(first))


def _checked(name):
    if name not in _SOURCES:
        raise ValueError(f"Unknown task: {name}")
    X, y, counts = _prepare(name, _download(_SOURCES[name]))
    if (len(y) < 150 or not 1 <= X.shape[1] <= 60 or np.bincount(y, minlength=2).min() < 30):
        raise ValueError(f"Unexpected sample dimensions or class count in {name}")
    return X, y, counts


def load_task(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Get one fixed sample. Only the first call needs network access."""
    X, y, _ = _checked(name)
    return X, y


def verify_panel(*, verbose: bool = False) -> str:
    """Verify all 20 snapshots and transformed arrays before running the experiment."""
    digest = hashlib.sha256()
    if verbose:
        print("task complete grouped unique sample features positives")
    for name in TASKS:
        X, y, counts = _checked(name)
        digest.update(name.encode("ascii") + b"\x00")
        digest.update(X.astype("<f8").tobytes() + y.tobytes())
        a, b = X[y == 0], X[y == 1]
        if (a.max(axis=0) < b.min(axis=0)).any() or (b.max(axis=0) < a.min(axis=0)).any():
            raise ValueError(f"Perfect single-threshold separation in {name}")
        if verbose:
            print(name, *counts, *X.shape, int(y.sum()))
    if digest.hexdigest() != PANEL_SHA256:
        raise ValueError(f"Unexpected transformed panel SHA-256: {digest.hexdigest()}")
    return digest.hexdigest()


if __name__ == "__main__":
    print("SHA-256", verify_panel(verbose=True))
