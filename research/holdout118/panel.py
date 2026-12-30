"""118. Previously unused empirical tables, shared numeric and native designs.

Only the external training partition defines the indicator vocabulary.  No
model selection, performance estimates or prediction code belong here.
"""

from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
import tempfile
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.preprocessing import OneHotEncoder

from research.hybrid071.data import _partition, _profile_keys


SEEDS = (118011, 118012, 118013)
_SAMPLE_SEED = 118000
_CAP = 8000
_CACHE = Path(__file__).resolve().parents[2] / "outputs/holdout118"
_TT = ("https://raw.githubusercontent.com/rfordatascience/tidytuesday/"
       "16d1730d725ebda7d60573a4732284675c8b2447/data")
_RD = ("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/"
       "1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv")
_UCI = "https://archive.ics.uci.edu/static/public"


@dataclass(frozen=True)
class Source:
    url: str
    file: str
    sha256: str
    raw_rows: int
    rows: int
    label: str
    positive: int | bool | str
    features: tuple[str, ...]
    categorical: tuple[str, ...]
    key: tuple[str, ...] = ()


@dataclass(frozen=True)
class Design:
    x: np.ndarray
    y: np.ndarray
    test: np.ndarray
    yt: np.ndarray
    groups: np.ndarray
    native_train: pd.DataFrame
    native_test: pd.DataFrame
    cat_features: list[int]
    tr_rows: np.ndarray
    test_rows: np.ndarray


_SOURCES = {
    "taxitip": Source(
        f"{_RD}/modeldata/taxi.csv", "modeldata_taxi.csv",
        "62ef3cda977571d7fc198b51c9b80050b6c5a65443bfa04161a5eb463c253d66",
        10000, 8000, "tip", "yes",
        ("distance", "company", "local", "dow", "month", "hour",),
        ("company", "local", "dow", "month",),
    ),
    "hpc": Source(
        f"{_RD}/modeldata/hpc_data.csv", "modeldata_hpc_data.csv",
        "3c5aedf52d915667bcfe0e473196088066626c52ac0f923783bd68753c344157",
        4331, 4331, "class", "VF",
        (
            "protocol", "compounds", "input_fields", "iterations", "num_pending", "hour",
            "day",
        ),
        ("protocol", "day",),
        ("protocol", "compounds", "input_fields", "iterations",),
    ),
    "delivery": Source(
        f"{_RD}/modeldata/deliveries.csv", "modeldata_deliveries.csv",
        "421a04142cea7ed0aa379b96a22565d2b9934f724a79f76f9be9302c29d18ad8",
        10012, 8000, "time_to_delivery", ">30",
        (
            "hour", "day", "distance", "item_01", "item_02", "item_03", "item_04", "item_05",
            "item_06", "item_07", "item_08", "item_09", "item_10", "item_11", "item_12",
            "item_13", "item_14", "item_15", "item_16", "item_17", "item_18", "item_19",
            "item_20", "item_21", "item_22", "item_23", "item_24", "item_25", "item_26",
            "item_27",
        ),
        ("day",),
    ),
    "scotcvd": Source(
        f"{_RD}/CardioDataSets/scottish_CVD_df.csv", "CardioDataSets_scottish_CVD_df.csv",
        "fbc9c31c99dceb6efa205b64e615ff851a53705d6858fbd5fa1f8320f7b560fb",
        8804, 8000, "cvddef", 1,
        ("age", "sex", "sc", "carstair", "smoke",),
        ("sex", "sc", "smoke",),
        ("area",),
    ),
    "bachelor": Source(
        f"{_RD}/wooldridge/twoyear.csv", "wooldridge_twoyear.csv",
        "db62766cbe58d940eb194ee054c62486a233b82cf2945ca267248448e4c9a4e8",
        6763, 6763, "BA", 1,
        ("phsrank", "stotal", "female", "region", "citysize",),
        ("female", "region", "citysize",),
    ),
    "vietfarm": Source(
        f"{_RD}/Ecdat/VietNamH.csv", "Ecdat_VietNamH.csv",
        "363f2d187d829fb2b975cd4547b6a1056dfd65bbfa66db26a948ac2fd8141835",
        5999, 5999, "farm", "yes",
        ("age", "sex", "educyr", "urban", "hhsize", "lnrlfood",),
        ("sex", "urban",),
        ("commune",),
    ),
    "bd1988": Source(
        f"{_RD}/mlmRev/Contraception.csv", "mlmRev_Contraception.csv",
        "dd76de5f4f1fb57081b01ef0f81581cd928ad545d13feb8bf7d337d71e690034",
        1934, 1934, "use", "Y",
        ("age", "urban", "livch",),
        ("urban", "livch",),
    ),
    "guprenat": Source(
        f"{_RD}/mlmRev/guPrenat.csv", "mlmRev_guPrenat.csv",
        "66a5e9473f78cb3e848f5f0fe32dbc2ec9bab1bdef519d200151993bf272789e",
        2449, 1558, "prenat", "Modern",
        ("motherAge", "birthOrd", "indig", "husEmpl", "pcInd81", "ssDist",),
        ("motherAge", "birthOrd", "indig", "husEmpl",),
        ("cluster",),
    ),
    "solder": Source(
        f"{_RD}/rpart/solder.csv", "rpart_solder.csv",
        "a1a90f7456a8ee043e3b6b6297527517a74e6e9960045907e3bc6193aaef8eee",
        900, 900, "skips", ">0",
        ("Opening", "Solder", "Mask", "PadType",),
        ("Opening", "Solder", "Mask", "PadType",),
        ("Opening", "Solder", "Mask",),
    ),
    "quakeprep": Source(
        f"{_RD}/fivethirtyeight/san_andreas.csv", "fivethirtyeight_san_andreas.csv",
        "564a2a5902ea7e0f8ea87e6c370ef6613505a2d1184c29934c0b8233744ec13d",
        1013, 978, "prepared", True,
        (
            "experience", "fam_san_andreas", "fam_yellowstone", "age", "hhold_income",
            "region",
        ),
        (
            "experience", "fam_san_andreas", "fam_yellowstone", "age", "hhold_income",
            "region",
        ),
    ),
    "agency": Source(
        f"{_TT}/2025/2025-02-18/agencies.csv", "agencies.csv",
        "a0444208f2b97e87669deac782d1bb5c03ad130ce6e70ab4458be9d99ca60420",
        19166, 8000, "is_nibrs", True,
        ("latitude", "longitude", "agency_type", "state_abbr",),
        ("agency_type", "state_abbr",),
    ),
    "treatment": Source(
        f"{_TT}/2022/2022-09-20/HydroWASTE_v10.csv", "HydroWASTE_v10.csv",
        "af040d9b4fdc93bab2eb8d1b52985f5bacc6b0db9f16795c29e31c10fb615dd4",
        58502, 8000, "LEVEL", "Advanced",
        ("LAT_WWTP", "LON_WWTP", "POP_SERVED", "RIVER_DIS", "COAST_10KM", "COAST_50KM",),
        (),
    ),
    "coopgame": Source(
        f"{_TT}/2022/2022-01-25/details.csv", "details.csv",
        "f49ca5c4f36c9cb881e7f42fba1407512b8e1fbbf1a53040211d36c53c46fedc",
        21631, 8000, "boardgamemechanic", "coop",
        (
            "yearpublished", "minplayers", "maxplayers", "minplaytime", "maxplaytime",
            "minage",
        ),
        (),
    ),
    "coffeebean": Source(
        f"{_TT}/2024/2024-05-14/coffee_survey.csv", "coffee_survey.csv",
        "a8eaca22921481ceb2151667851c684d8de79754aa6a1f0b19dc8d419dee2272",
        4042, 3531, "know_source", "Yes",
        ("age", "cups", "favorite", "strength", "roast_level", "caffeine", "expertise",),
        ("age", "cups", "favorite", "strength", "roast_level", "caffeine",),
    ),
    "uspay": Source(
        f"{_TT}/2021/2021-05-18/survey.csv", "survey.csv",
        "d359572d94981a18502f5f5859ea24d4c85c0de553a0a4ee58584b7bad009734",
        26232, 8000, "annual_salary", ">=100000",
        (
            "how_old_are_you", "overall_years_of_professional_experience",
            "years_of_experience_in_field", "highest_level_of_education_completed", "sector",
        ),
        (
            "how_old_are_you", "overall_years_of_professional_experience",
            "years_of_experience_in_field", "highest_level_of_education_completed", "sector",
        ),
    ),
    "landmark": Source(
        f"{_TT}/2026/2026-09-01/world_castles.csv", "world_castles.csv",
        "9f4646c6e98ca68352e6cf060304b414ac89275445c97897f39dad45db72e56b",
        5793, 3592, "category", "ruin",
        ("lat", "lon", "year",),
        (),
    ),
    "recipecook": Source(
        f"{_TT}/2025/2025-09-16/all_recipes.csv", "all_recipes.csv",
        "6749502d28c20e576842f00bea09462ad07ae60ae33a9db476437b95bbb60a2a",
        14426, 7958, "cook_time", ">0",
        ("calories", "fat", "carbs", "protein", "prep_time", "servings",),
        (),
    ),
    "meteorite": Source(
        f"{_TT}/2019/2019-06-11/meteorites.csv", "meteorites.csv",
        "dea9a2f630c660d0d9d53cfbcb49eecb376bfe756199013c007d8846a540856b",
        45716, 8000, "fall", "Fell",
        ("lat", "long", "mass",),
        (),
    ),
    "volcano": Source(
        f"{_TT}/2020/2020-05-12/volcano.csv", "volcano.csv",
        "3ab7c7b02f813d68512a360d1f2da23098409b564a70f0e84610db8fdad9f8f8",
        958, 958, "primary_volcano_type", "strato",
        ("latitude", "longitude", "elevation", "tectonic_settings", "major_rock_1",),
        ("tectonic_settings", "major_rock_1",),
    ),
    "cheese": Source(
        f"{_TT}/2024/2024-06-04/cheeses.csv", "cheeses.csv",
        "8252249c12ca7231e07786fb3f55be562a06e6d64aea6a685ebf5c92454b96e2",
        1187, 571, "vegetarian", True,
        ("milk", "texture_type", "rind", "color",),
        ("milk", "texture_type", "rind", "color",),
    ),
    "ipflift": Source(
        f"{_TT}/2019/2019-10-08/ipf_lifts.csv", "ipf_lifts.csv",
        "4dbfcdc6dd88729903695b6be942dbf63bb20500ae00f6e9b080e58a6ca8ed5c",
        41152, 8000, "place", "DQ",
        ("sex", "equipment", "age", "bodyweight_kg", "year",),
        ("sex", "equipment",),
        ("date", "meet_name",),
    ),
    "firearea": Source(
        f"{_UCI}/162/data.csv", "uci162.csv",
        "0d6586a1fa52f55bef48578aef14eb97273f1e9330e1a53423df497a77065253",
        517, 517, "area", ">0",
        (
            "X", "Y", "month", "day", "FFMC", "DMC", "DC", "ISI", "temp", "RH", "wind",
            "rain",
        ),
        ("month", "day",),
        ("month", "day", "FFMC", "DMC", "DC", "ISI", "temp", "RH", "wind", "rain",),
    ),
    "assam": Source(
        f"{_UCI}/582/data.csv", "uci582.csv",
        "24822d2bc9ca1aa62bc7df47f6da5fc2688c65b7d85ec3886b9577cc1622d3e1",
        666, 666, "Performance", "Excellent",
        (
            "Gender", "coaching", "Class_ten_education", "twelve_education", "medium",
            "Class_X_Percentage", "Class_XII_Percentage", "Father_occupation",
            "Mother_occupation",
        ),
        (
            "Gender", "coaching", "Class_ten_education", "twelve_education", "medium",
            "Class_X_Percentage", "Class_XII_Percentage", "Father_occupation",
            "Mother_occupation",
        ),
    ),
    "repurchase": Source(
        f"{_UCI}/352/data.csv", "uci352.csv",
        "a2f79bbdd4463df6db8a3f5a50b9c980ae8f645a370bf5e2c0d6097f9e817b05",
        541909, 2958, "future", True,
        (
            "invoices", "products", "active_days", "units", "spend", "mean_price",
            "first_day", "recency", "uk",
        ),
        ("uk",),
    ),
}


def tasks() -> list[str]:
    return list(_SOURCES)


def categorical_tasks() -> list[str]:
    return [task for task, s in _SOURCES.items() if s.categorical]


def metadata(task: str) -> dict[str, int]:
    s = _SOURCES[task]
    return {"rows": s.rows, "features": len(s.features), "categories": len(s.categorical)}


def _bytes(source: Source) -> bytes:
    path = _CACHE / source.file
    cached = path.is_file()
    if cached:
        raw = path.read_bytes()
    else:
        with urlopen(source.url, timeout=120) as feed:
            raw = feed.read()
    if hashlib.sha256(raw).hexdigest() != source.sha256:
        raise ValueError(f"{path}: SHA256 mismatch")
    if not cached:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            temp.write(raw)
        Path(temp.name).replace(path)
    return raw


def _read(source: Source) -> pd.DataFrame:
    encoding = "latin1" if source.file == "HydroWASTE_v10.csv" else "utf8"
    frame = pd.read_csv(io.BytesIO(_bytes(source)), encoding=encoding, low_memory=False)
    if len(frame) != source.raw_rows:
        raise ValueError(f"{source.file}: unexpected raw sample size")
    return frame


def _one(frame, *key):
    """Choose one representative independently of target values."""
    return frame.dropna(subset=list(key)).sample(
        frac=1., random_state=_SAMPLE_SEED).drop_duplicates(list(key))


def _locations(df, lat, lon, digits):
    return _one(df.assign(_lat=df[lat].round(digits), _lon=df[lon].round(digits)),
                "_lat", "_lon")


def _norm(s):
    return s.str.strip().str.casefold().str.replace(r"\s+", " ", regex=True).replace("", np.nan)


def _customer(frame):
    # Every feature and eligibility decision uses pre-July purchases only.
    sale = frame[frame.InvoiceNo.str.isdigit() & frame.StockCode.str.match(r"^\d{5}")
                 & frame.Quantity.gt(0) & frame.UnitPrice.gt(0) & frame.CustomerID.notna()].copy()
    sale["day"] = pd.to_datetime(sale.InvoiceDate, format="%m/%d/%Y %H:%M").dt.normalize()
    cutoff = pd.Timestamp("2011-07-01")
    history = sale[sale.day < cutoff].copy()
    history["value"] = history.UnitPrice * history.Quantity
    history["source_row"] = history.index
    history["domestic"] = history.Country.eq("United Kingdom")
    customers = history.groupby("CustomerID").agg(
        invoices=("InvoiceNo", "nunique"), products=("StockCode", "nunique"),
        active_days=("day", "nunique"), units=("Quantity", "sum"), spend=("value", "sum"),
        mean_price=("UnitPrice", "mean"), start=("day", "min"), last=("day", "max"),
        uk=("domestic", "all"), source_row=("source_row", "min"))
    customers["first_day"] = (customers.start - pd.Timestamp("2010-12-01")).dt.days
    customers["recency"] = (cutoff - customers["last"]).dt.days
    customers["future"] = customers.index.isin(sale.loc[sale.day >= cutoff, "CustomerID"])
    return customers.set_index("source_row")


def _indicator_name(frame, cols):
    if not frame[cols].isin([0, 1]).all().all() or frame[cols].sum(axis=1).gt(1).any():
        raise ValueError("Invalid one-of-k input")
    return frame[cols].idxmax(axis=1).where(frame[cols].sum(axis=1).ne(0), "other")


def _filter(task, df):
    if task == "taxitip":
        return df[df.distance.gt(0)]
    if task == "bachelor":
        df = _one(df, "id")
        df["citysize"] = _indicator_name(
            df, ["smcity", "medcity", "submed", "lgcity", "sublg", "vlgcity", "subvlg"])
        df["region"] = _indicator_name(df, ["ne", "nc", "south"])
    elif task == "scotcvd":
        df = _one(df, "id")
    elif task == "bd1988":
        df = _one(df, "woman")
    elif task == "guprenat":
        df = _one(df, "mom")
    elif task == "agency":
        df = df[df.latitude.between(18, 72) & df.longitude.between(-180, 180)
                & df.longitude.ne(0) & df.agency_type.ne("Unknown")]
        df = _locations(_one(df, "ori"), "latitude", "longitude", 3)
    elif task == "treatment":
        df = df[df.QUAL_LEVEL.eq(1) & df.QUAL_POP.isin([1, 2]) & df.POP_SERVED.gt(0)
                & df.LEVEL.isin(["Primary", "Secondary", "Advanced"])]
        df = _locations(_one(df, "SOURCE", "ORG_ID"), "LAT_WWTP", "LON_WWTP", 3)
    elif task == "coopgame":
        df = df[df.boardgameimplementation.isna() & df.yearpublished.between(1900, 2021)
                & df.minplayers.gt(0) & df.maxplayers.ge(df.minplayers) & df.minage.gt(0)
                & df.minplaytime.gt(0) & df.maxplaytime.ge(df.minplaytime)]
        df = _one(df.assign(title=_norm(df.primary)), "title")
    elif task == "coffeebean":
        df = _one(df, "submission_id")
    elif task == "uspay":
        sectors = {
            "Computing or Tech": "technology", "Engineering or Manufacturing": "technology",
            "Education (Higher Education)": "education",
            "Education (Primary/Secondary)": "education",
            "Health care": "care", "Social Work": "care",
            "Accounting, Banking & Finance": "finance", "Insurance": "finance",
            "Government and Public Administration": "public", "Nonprofits": "nonprofit",
            "Retail": "sales", "Sales": "sales", "Law": "law",
        }
        us = _norm(df.country).isin(["us", "usa", "united states", "united states of america"])
        df = df[us & df.currency.eq("USD") & df.annual_salary.between(1000, 1_000_000)
                & df.industry.notna()].copy()
        df["sector"] = df.industry.map(sectors).fillna("other")
    elif task == "landmark":
        df = _locations(_one(df, "qid"), "lat", "lon", 3)
    elif task == "recipecook":
        df = _one(df.assign(title=_norm(df.name), creator=_norm(df.author)), "title")
        df = _one(_one(df, "ingredients"), "creator")
    elif task == "meteorite":
        df = df[df.name_type.eq("Valid") & df.mass.gt(0) & df.lat.between(-90, 90)
                & df.long.between(-180, 180) & (df.lat.ne(0) | df.long.ne(0))]
        df = _locations(df, "lat", "long", 2)
    elif task == "volcano":
        df = _locations(df, "latitude", "longitude", 3)
    elif task == "cheese":
        df = df.assign(texture_type=df.type.str.split(",").str[0].str.strip())
    elif task == "ipflift":
        df = df[df.event.eq("SBD") & df.age.between(14, 90) & df.bodyweight_kg.gt(0)]
        athlete = _norm(df.name).str.replace(r" #\d+$", "", regex=True)
        df = _one(df.assign(athlete=athlete), "athlete")
        df = df[df.place.eq("DQ") | df.place.str.isdigit()].copy()
        df["year"] = pd.to_datetime(df.date).dt.year
    elif task == "repurchase":
        df = _customer(df)
    return df


def _prepare(task):
    s = _SOURCES[task]
    frame = _filter(task, _read(s))
    fields = list(dict.fromkeys((s.label, *s.features, *s.key)))
    frame = frame[fields].dropna()
    if len(frame) > _CAP:
        frame = frame.sample(n=_CAP, random_state=_SAMPLE_SEED)
    values = frame.pop(s.label)
    if s.positive == "coop":
        positive = values.str.contains("'Cooperative Game'", regex=False)
    elif s.positive == "strato":
        positive = values.isin(["Stratovolcano", "Stratovolcano(es)"])
    elif s.positive == ">0":
        positive = values > 0
    elif s.positive == ">30":
        positive = values > 30
    elif s.positive == ">=100000":
        positive = values >= 100000
    else:
        positive = values == s.positive
    for name in s.features:
        if name in s.categorical:
            frame[name] = frame[name].astype(str).str.strip().astype(object)
        else:
            frame[name] = pd.to_numeric(frame[name]).astype(np.float64)
    objects = pd.MultiIndex.from_frame(frame[list(s.key)]) if s.key else None
    return frame[list(s.features)], positive.to_numpy(dtype=np.int8), objects


def _components(frame, objects):
    """Combine exact predictor profiles and source-specific object keys transitively."""
    profile, _ = pd.factorize(pd.MultiIndex.from_frame(frame))
    if objects is None:
        return profile
    if len(objects) != len(frame):
        raise ValueError("Invalid source key length")
    other, _ = pd.factorize(objects)
    if np.any(other < 0):
        raise ValueError("Missing source key")
    # Bipartite graph. Each observation joins one profile to one source key.
    n = profile.max() + 1
    shape = n + other.max() + 1
    edges = coo_matrix((np.ones(len(frame)), (profile, n+other)), shape=(shape, shape))
    _, component = connected_components(edges, directed=False)
    return component[profile]


def _design(frame, y, cat_features, seed, objects=None):
    ids = _components(frame, objects)
    train, test = _partition(ids, seed)
    numeric = [j for j in range(frame.shape[1]) if j not in cat_features]
    x = frame.iloc[:, numeric].to_numpy(dtype=np.float64)
    groups = np.array(numeric, dtype=np.int64)
    if cat_features:
        categories = frame.iloc[:, cat_features]
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        encoder.fit(categories.iloc[train])
        x = np.column_stack((x, encoder.transform(categories)))
        groups = np.r_[groups, np.repeat(cat_features, [len(c) for c in encoder.categories_])]
    if x.shape[1] > 80 or not np.isfinite(x).all():
        raise ValueError("Invalid feature matrix")
    keys = _profile_keys(x)
    if any(np.isin(a[test], a[train]).any() for a in (keys, ids)):
        raise ValueError("Overlapping train and test profiles or source keys")
    if not frame.index.is_unique:
        raise ValueError("Duplicate source row")
    if any(not np.array_equal(np.unique(y[i]), [0, 1]) for i in (train, test)):
        raise ValueError("Missing class in fixed split")
    return Design(x[train], y[train], x[test], y[test], groups,
                  frame.iloc[train].reset_index(drop=True), frame.iloc[test].reset_index(drop=True),
                  cat_features, frame.index.to_numpy()[train], frame.index.to_numpy()[test])


def load_design(task: str, seed: int) -> Design:
    s = _SOURCES[task]
    frame, y, objects = _prepare(task)
    if len(frame) != s.rows:
        raise ValueError(f"{task}: unexpected sample size")
    return _design(frame, y, [s.features.index(k) for k in s.categorical], seed, objects)


def load_split(task: str, seed: int):
    d = load_design(task, seed)
    return d.x, d.y, d.test, d.yt


def load_groups(task: str, seed: int) -> np.ndarray:
    return load_design(task, seed).groups


def load_native(task: str, seed: int):
    d = load_design(task, seed)
    return d.native_train, d.y, d.native_test, d.yt, d.cat_features
