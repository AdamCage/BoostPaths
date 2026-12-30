"""102. Six large observational tables. No prediction, scoring or model imports."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.preprocessing import OneHotEncoder

from research.hybrid071.data import _partition, _profile_keys


_CACHE = Path(__file__).resolve().parents[2] / "outputs/large102"
_RD = ("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/"
       "1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv")
_TT = ("https://raw.githubusercontent.com/rfordatascience/tidytuesday/"
       "16d1730d725ebda7d60573a4732284675c8b2447/data")
_CAP = 120_000
_SAMPLE_SEED = 102000


@dataclass(frozen=True)
class Source:
    url: str
    sha256: str
    rows: int
    raw: tuple[str, ...]
    outcome: str
    positive: int | str
    numeric: tuple[str, ...]
    nominal: tuple[str, ...]
    keys: tuple[tuple[str, ...], ...]


_SOURCES = {
    "diamonds": Source(
        f"{_RD}/ggplot2/diamonds.csv",
        "974c2ce1c1ce245508bd357ca11a7fba2b37813ecf0f1158808a9249ebff67a1", 53940,
        ("carat", "cut", "color", "clarity", "depth", "table", "price", "x", "y", "z"),
        "price", 5000,
        ("carat", "depth", "table", "x", "y", "z"), ("cut", "color", "clarity"),
        (("carat", "x", "y", "z"),),
    ),
    "jfk": Source(
        f"{_RD}/nycflights13/flights.csv",
        "b791a2590c9167aa0bd3cb45af3f64101180878cf088c183eae4011e3a654f42", 336776,
        ("year", "month", "day", "origin", "carrier", "flight", "distance",
         "sched_dep_time", "sched_arr_time", "dep_delay"),
        "dep_delay", 15,
        ("departure_min", "arrival_min", "distance"), ("month", "weekday", "carrier"),
        (("carrier", "flight"),),
    ),
    "epa": Source(
        f"{_TT}/2019/2019-10-15/big_epa_cars.csv",
        "064611f22b99ac6bbb0658a96b1529bdc10a90c86531da1c165900d6c6be10ef", 41804,
        ("year", "make", "model", "cylinders", "displ", "VClass", "drive", "trany",
         "fuelType1", "atvType", "comb08"),
        "comb08", 25,
        ("year", "cylinders", "displ"), ("VClass", "drive", "manual", "fuelType1"),
        (("make", "model", "year"),),
    ),
    "altfuel": Source(
        f"{_TT}/2022/2022-03-01/stations.csv",
        "579ff6a6005d6ab49388f6a7b3b1c2cb977ef41d2de4e16a80b410dce12f3914", 59927,
        ("LATITUDE", "LONGITUDE", "FUEL_TYPE_CODE", "OPEN_DATE", "ACCESS_CODE",
         "STATUS_CODE", "STREET_ADDRESS", "ZIP"),
        "ACCESS_CODE", "private",
        ("LATITUDE", "LONGITUDE", "opened"), ("FUEL_TYPE_CODE",),
        (("LATITUDE", "LONGITUDE"), ("ZIP", "site")),
    ),
    "bayrent": Source(
        f"{_TT}/2022/2022-07-05/rent.csv",
        "d62b36e96e10a1fffa700839dae63f57a7337e24a6fe29ab61309793633d3f07", 200796,
        ("post_id", "date", "year", "county", "price", "beds", "sqft", "room_in_apt"),
        "price", 2000,
        ("year", "beds", "sqft"), ("month", "county"),
        (("county", "beds", "sqft"),),
    ),
    "sftrees": Source(
        f"{_TT}/2020/2020-01-28/sf_trees.csv",
        "b44e6e0817b6075f18e29bafbf3cd94e29b28213600da3d431bf13f4732f364d", 192987,
        ("tree_id", "latitude", "longitude", "dbh", "site_info", "address", "caretaker"),
        "caretaker", "Private",
        ("latitude", "longitude", "dbh"), ("site_info",),
        (("latitude", "longitude"), ("site",)),
    ),
}


def tasks() -> list[str]:
    return list(_SOURCES)


def _read(source):
    path = _CACHE / source.url.rsplit("/", 1)[-1]
    cached = path.is_file()
    if cached:
        raw = path.read_bytes()
    else:
        with urlopen(source.url, timeout=120) as response:
            raw = response.read()
    if sha256(raw).hexdigest() != source.sha256:
        raise ValueError(f"{path.name}: unexpected SHA-256")
    if not cached:
        _CACHE.mkdir(exist_ok=True, parents=True)
        with NamedTemporaryFile(dir=_CACHE, delete=False) as file:
            file.write(raw)
        Path(file.name).replace(path)
    df = pd.read_csv(BytesIO(raw), low_memory=False, usecols=source.raw, dtype={"ZIP": "string"})
    if len(df) != source.rows:
        raise ValueError(f"{path.name}: changed row count")
    return df


def _site(series):
    return series.str.casefold().str.replace(r"\W+", "", regex=True).replace("", np.nan)


def _minutes(hhmm):
    if not (hhmm.dropna().between(0, 2359) & (hhmm.dropna() % 100 < 60)).all():
        raise ValueError("Invalid scheduled time")
    return 60*(hhmm // 100)+hhmm % 100


def _prepare(name, df):
    """All exclusions concern eligibility, availability or physical validity."""
    s = _SOURCES[name]
    if name == "diamonds":
        df = df[(df[["x", "y", "z", "carat"]] > 0).all(axis=1)]
    elif name == "jfk":
        df = df[df.origin == "JFK"]
        if df.duplicated(["year", "month", "day", "carrier", "flight"]).any():
            raise ValueError("Duplicate scheduled flight")
        df = df.assign(weekday=pd.to_datetime(df[["year", "month", "day"]]).dt.day_of_week,
                       departure_min=_minutes(df.sched_dep_time),
                       arrival_min=_minutes(df.sched_arr_time))
    elif name == "epa":
        df = df[(df.year != 2004) & ~df.atvType.isin(["EV", "Plug-in Hybrid"])
                & (df.fuelType1 != "Electricity") & df.trany.notna()]
        df = df.assign(manual=df.trany.str.startswith("Manual").astype(int))
    elif name == "altfuel":
        df = df[df.STATUS_CODE == "E"]
        df = df.assign(opened=pd.to_numeric(df.OPEN_DATE.str[:4]), site=_site(df.STREET_ADDRESS))
    elif name == "bayrent":
        if not df.post_id.is_unique or df.post_id.isna().any():
            raise ValueError("Duplicate or missing posting")
        df = df[(df.county != "san francisco") & (df.room_in_apt == 0) & (df.sqft > 0)]
        df = df.assign(month=(df.date // 100) % 100)
        if not (df.month.between(1, 12) & (df.date // 10000 == df.year)).all():
            raise ValueError("Invalid posting date")
    elif name == "sftrees":
        if not df.tree_id.is_unique or df.tree_id.isna().any():
            raise ValueError("Duplicate or missing tree")
        df = df[(df.dbh > 0) & (df.site_info != ":") & df.latitude.between(37, 38)
                & df.longitude.between(-123, -122)]
        df = df.assign(site=_site(df.address))
    needed = [s.outcome, *s.numeric, *s.nominal, *(field for key in s.keys for field in key)]
    return df.dropna(subset=list(dict.fromkeys(needed)))


def _sample(df):
    if not 35_000 <= len(df) <= 250_000:
        raise ValueError("Expected 35,000 to 250,000 complete eligible rows")
    return df if len(df) <= _CAP else df.sample(n=_CAP, random_state=_SAMPLE_SEED)


def _components(df, keys):
    """Join all rows sharing a profile or source key, including transitive links."""
    n = len(df)
    labels = [pd.factorize(pd.MultiIndex.from_frame(df[list(cols)]))[0] for cols in keys]
    anchors = [np.full(code.max()+1, n, dtype=np.int64) for code in labels]
    rows = np.arange(n)
    for code, anchor in zip(labels, anchors, strict=True):
        np.minimum.at(anchor, code, rows)
    linked = np.concatenate([anchor[code] for code, anchor in zip(labels, anchors, strict=True)])
    edges = coo_matrix((np.ones(len(linked), dtype=np.int8), (np.tile(rows, len(keys)), linked)),
                       shape=(n, n))
    _, groups = connected_components(edges, directed=False)
    return groups


def _encode(frame, source, train):
    x = frame[list(source.numeric)].to_numpy(dtype=np.float64)
    fields = frame[list(source.nominal)]
    code = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit(fields.iloc[train])
    return np.column_stack((x, code.transform(fields)))


def _split(frame, source, seed):
    profile = source.numeric + source.nominal
    groups = _components(frame, (profile, *source.keys))
    train, test = _partition(groups, seed)
    x = _encode(frame, source, train)
    if x.shape[1] > 150 or not np.isfinite(x).all():
        raise ValueError("Invalid design matrix")
    encoded = _profile_keys(x)
    if np.isin(encoded[test], encoded[train]).any() or np.isin(groups[test], groups[train]).any():
        raise ValueError("Object or profile on both sides of the split")
    values = frame[source.outcome]
    y = (values >= source.positive if isinstance(source.positive, int)
         else values == source.positive).to_numpy(dtype=np.int8)
    if any(not np.array_equal(np.unique(y[i]), [0, 1]) for i in (train, test)):
        raise ValueError("Missing class in fixed split")
    return x, y, train, test, groups


def load_split(name: str, seed: int):
    if name not in _SOURCES:
        raise ValueError(f"Unknown large panel task: {name}")
    source = _SOURCES[name]
    frame = _sample(_prepare(name, _read(source)))
    x, y, train, test, _ = _split(frame, source, seed)
    return x[train], y[train], x[test], y[test]
