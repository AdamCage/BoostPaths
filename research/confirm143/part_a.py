"""Panel 143A. Shared numeric/native designs without any fitted predictors."""

import hashlib
import io
from pathlib import Path
import tempfile
from urllib.request import urlopen

import numpy as np
import pandas as pd

from research.holdout131.panel import Design, Source, _design


SEEDS = (143011, 143012, 143013)
_CACHE = Path(__file__).resolve().parents[2] / "outputs/confirm143/a"
_RD = ("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/"
       "1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv")


_SOURCES = {
    "panes": Source(
        f"{_RD}/causaldata/gov_transfers.csv", "causaldata_gov_transfers.csv",
        "51312ecd5b3cb22b5dc027966a81e0a8579f24a708ce4b476674fc527652ebd0",
        1948, 1897, "Support", 1,
        ("Income_Centered", "Education", "Age", "Participation",),
        (),
    ),
    "sebudget": Source(
        f"{_RD}/AER/Municipalities.csv", "AER_Municipalities.csv",
        "54c923c38bdce7d9119281c03fb6dca213e006c7a1a1f75fb2236ea7fa066eec",
        2385, 2120, "gap", True,
        ("year", "expenditures", "revenues", "grants",),
        (),
        ("municipality",),
    ),
    "patentnext": Source(
        f"{_RD}/sandwich/InstInnovation.csv", "sandwich_InstInnovation.csv",
        "e468b2eea80a8d327dd907066926fc3095ba8cc859a748b669701f573422f503",
        6208, 5274, "patented", True,
        ("year", "sales", "capital", "randd", "employment", "sp500", "tobinq", "value", "institutions",),
        ("sp500",),
        ("company",),
    ),
    "grinnell": Source(
        f"{_RD}/Stat2Data/GrinnellHouses.csv", "Stat2Data_GrinnellHouses.csv",
        "e13dc8c17b647f9d9ea5a043da4fada53f6a092f2f0aaed0c680d5e3de809a62",
        929, 911, "discount", True,
        ("Bedrooms", "Baths", "SquareFeet", "YearBuilt", "OrigPrice",),
        (),
        ("house",),
    ),
    "swing2013": Source(
        f"{_RD}/Stat2Data/Kershaw.csv", "Stat2Data_Kershaw.csv",
        "3748a7b9cd1cbab634618aea564edf4369fa0987b3795024b7845b913a3f539b",
        3402, 3402, "Swing", "Yes",
        ("StartSpeed", "BatterNumber", "Inning", "InningSide", "BatterHand", "month", "hour",),
        ("InningSide", "BatterHand",),
        ("game",),
    ),
    "ibkrain": Source(
        f"{_RD}/crch/RainIbk.csv", "crch_RainIbk.csv",
        "1e1f4db555faabb310dd88dbcad8e2fc28e17fa0c4c8571298219699929e6d46",
        4971, 4757, "wet", True,
        (
            "ordinal", "rainfc.1", "rainfc.2", "rainfc.3", "rainfc.4", "rainfc.5", "rainfc.6",
            "rainfc.7", "rainfc.8", "rainfc.9", "rainfc.10", "rainfc.11",
        ),
        (),
        ("year",),
    ),
    "hurdat24": Source(
        f"{_RD}/dplyr/storms.csv", "dplyr_storms.csv",
        "f7c58accf7472a32ee92218afba12843ae3952529ce8247ba7ae0db6c7602b6c",
        20778, 7028, "escalates", True,
        ("year", "month", "hour", "lat", "long", "wind", "pressure",),
        (),
        ("name",),
    ),
    "denguegeo": Source(
        f"{_RD}/DAAG/dengue.csv", "DAAG_dengue.csv",
        "15aebc7837238eab76aa7751aff8611548f8a3124f9ae090385819e7e6d19303",
        2000, 1986, "NoYes", 1,
        ("humid", "humid90", "temp", "temp90", "trees", "trees90",),
        (),
        ("blockx", "blocky",),
    ),
    "webworm": Source(
        f"{_RD}/agridat/beall.webworms.csv", "agridat_beall.webworms.csv",
        "c525414237e4515af6d4e60c019e220c9e0f3d6b2c70114308c38417e4b41d78",
        1300, 1300, "any", True,
        ("row", "col", "spray", "lead",),
        ("spray", "lead",),
        ("block",),
    ),
    "pepperfield": Source(
        f"{_RD}/agridat/gumpertz.pepper.csv", "agridat_gumpertz.pepper.csv",
        "81dff564ded5cc51f787bca9eb6669198306214c530b80a7fda200bb698d5625",
        800, 791, "disease", "Y",
        ("field", "row", "quadrat", "water", "leaf",),
        ("field",),
        ("field", "blockx", "blocky",),
    ),
    "firstfocus": Source(
        f"{_RD}/bayesrules/big_word_club.csv", "bayesrules_big_word_club.csv",
        "8b93538d7c00ff4eaed9a1163cd36bf00720501d482e3cbc7842963ac7539bdf",
        818, 795, "distracted", True,
        (
            "age_months", "female", "kindergarten", "private_school", "title1",
            "free_reduced_lunch", "state",
        ),
        ("state",),
        ("school_id",),
    ),
    "fallgpa": Source(
        f"{_RD}/wooldridge/gpa2.csv", "wooldridge_gpa2.csv",
        "808cf7af464281a930e647bfb3db277f8971363f2a899e0ecbcbe2363f0cae42",
        4137, 4137, "below", True,
        ("sat", "verbmath", "hsize", "hsrank", "female",),
        (),
    ),
    "return24": Source(
        f"{_RD}/wooldridge/recid.csv", "wooldridge_recid.csv",
        "c1dd8fe916fb3be5d7c7e276ba3bd191d742b5383896d45dff427c6d9613ba84",
        1445, 1445, "within", True,
        (
            "alcohol", "drugs", "super", "married", "felon", "workprg", "property",
            "person", "priors", "educ", "rules", "age", "tserved",
        ),
        (),
    ),
    "wilms730": Source(
        f"{_RD}/survival/nwtco.csv", "survival_nwtco.csv",
        "2484933ed730f05f73fbce6af476a205fb29fef1b7ad75cd966a1a835161fa7a",
        4028, 3648, "relapsed", True,
        ("age", "stage", "study", "instit",),
        ("stage", "study", "instit",),
        ("seqno",),
    ),
    "fiincome": Source(
        f"{_RD}/openintro/reddit_finance.csv", "openintro_reddit_finance.csv",
        "89d7b585b7cc744f7ef70d02ef6c2133de89da2c65ecd643ba3713bb97a43016",
        1998, 1910, "pan_inc_chg", "Decreased",
        ("age", "gender", "edu", "rel_status", "children",),
        ("age", "gender", "edu", "rel_status", "children",),
    ),
    "acswork": Source(
        f"{_RD}/openintro/acs12.csv", "openintro_acs12.csv",
        "e3065a8e290ca0bdf5ff0b0bc498251e15cd34b6dc1ce562e68f63460e54f82c",
        2000, 1220, "employment", "employed",
        ("age", "gender", "lang", "married", "edu", "disability",),
        ("gender", "lang", "married", "edu", "disability",),
    ),
    "roaddecline": Source(
        f"{_RD}/AER/USSeatBelts.csv", "AER_USSeatBelts.csv",
        "97a83f4d0a11b11189bc945012ed91700ec89f06f5cbab3318802479eabcc67c",
        765, 714, "decreased", True,
        (
            "year", "miles", "fatalities", "speed65", "speed70", "drinkage", "alcohol",
            "income", "age", "enforce",
        ),
        ("speed65", "speed70", "drinkage", "alcohol", "enforce",),
        ("state",),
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
    frame = pd.read_csv(io.BytesIO(_bytes(source)), encoding="utf8", low_memory=False)
    if len(frame) != source.raw_rows:
        raise ValueError(f"{source.file}: unexpected raw sample size")
    return frame


def _next_year(df, key):
    """Match only consecutive years of the same unit, keeping the predictor row."""
    if df.duplicated([key, "year"]).any():
        raise ValueError(f"Duplicated {key} year")
    future = df.sort_values([key, "year"]).groupby(key).shift(-1)
    future = future.reindex(df.index)
    keep = future.year.eq(df.year+1)
    return df.loc[keep].copy(), future.loc[keep]


def _storms(df):
    # The table truncates timestamps to hours. Drop ambiguous predictor hours,
    # and search for a hurricane status only at strictly later hours.
    date = pd.to_datetime(df[["year", "month", "day", "hour"]])
    future = date.where(df.status.eq("hurricane")).sort_index()
    next_hit = future.groupby(df.name).bfill()
    if not date.groupby(df.name).agg(lambda s: s.is_monotonic_increasing).all():
        raise ValueError("Unordered storm times")
    use = (df.year.ge(1979) & df.status.eq("tropical storm")
           & ~df.assign(stamp=date).duplicated(["name", "stamp"], keep=False))
    return df.assign(escalates=(next_hit-date).between(
        pd.Timedelta(0), pd.Timedelta(hours=24), inclusive="right")).loc[use]


def _filter(task, df):
    if task == "sebudget":
        df, nxt = _next_year(df, "municipality")
        df["gap"] = nxt.expenditures > nxt.revenues+nxt.grants
    elif task == "roaddecline":
        df, nxt = _next_year(df, "state")
        df["decreased"] = nxt.fatalities < df.fatalities
    elif task == "patentnext":
        df, nxt = _next_year(df, "company")
        df["patented"] = nxt.patents.gt(0)
    elif task == "grinnell":
        df["house"] = df.Address.str.casefold().str.replace(r"[^a-z0-9]", "", regex=True)
        df["discount"] = df.SalePrice < df.OrigPrice
    elif task == "swing2013":
        stamp = pd.to_datetime(df.Time, utc=True)-pd.Timedelta(hours=7)
        df["game"] = stamp.dt.date
        df["month"] = stamp.dt.month
        df["hour"] = stamp.dt.hour
    elif task == "ibkrain":
        stamp = pd.to_datetime(df.rownames, format="%Y-%m-%d")
        df["ordinal"] = stamp.dt.day_of_year
        df["year"] = stamp.dt.year
        df["wet"] = df.rain > 0
        df = df.loc[df.ordinal.between(9, 357)]
    elif task == "hurdat24":
        df = _storms(df)
    elif task == "denguegeo":
        df["blockx"] = np.floor((df.Xmin+df.Xmax)/20)
        df["blocky"] = np.floor((df.Ymin+df.Ymax)/20)
    elif task == "webworm":
        df["any"] = df.y > 0
    elif task == "pepperfield":
        df["blockx"] = (df.row-1)//5
        df["blocky"] = (df.quadrat-1)//5
    elif task == "firstfocus":
        df = df.dropna(subset=["distracted_a1"]).copy()
        df["distracted"] = df.distracted_a1.gt(0)
    elif task == "fallgpa":
        df["below"] = df.colgpa < 2
    elif task == "return24":
        df = df[df.follow.ge(24)].copy()
        df["within"] = df.cens.eq(0) & df.durat.le(24)
    elif task == "wilms730":
        df = df[df.rel.eq(1) | df.edrel.ge(730)].copy()
        df["relapsed"] = df.rel.eq(1) & df.edrel.le(730)
    elif task == "acswork":
        df = df[df.age.between(18, 64)]
    return df


def _prepare(task):
    s = _SOURCES[task]
    frame = _filter(task, _read(s))
    fields = list(dict.fromkeys((s.label, *s.features, *s.key)))
    frame = frame[fields].dropna()
    values = frame.pop(s.label)
    positive = values == s.positive
    for name in s.features:
        if name in s.categorical:
            frame[name] = frame[name].astype(str).str.strip().astype(object)
        else:
            frame[name] = pd.to_numeric(frame[name]).astype(np.float64)
    objects = pd.MultiIndex.from_frame(frame[list(s.key)]) if s.key else None
    return frame[list(s.features)], positive.to_numpy(dtype=np.int8), objects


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
