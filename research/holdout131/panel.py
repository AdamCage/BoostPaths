"""131. Previously unused empirical tables, shared numeric and native designs.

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


SEEDS = (131011, 131012, 131013)
_SAMPLE_SEED = 131000
_CAP = 8000
_CACHE = Path(__file__).resolve().parents[2] / "outputs/holdout131"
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
    "crancheck": Source(
        f"{_RD}/modeldata/check_times.csv", "modeldata_check_times.csv",
        "60bd21e3a2ed12f9ff537acd04cbb83072deb48faf1c96c4ec1e56dfd35ac2d7",
        13626, 8000, "slow", True,
        (
            "authors", "imports", "suggests", "depends", "Roxygen", "gh", "rforge", "descr",
            "r_count", "r_size", "ns_import", "ns_export", "s3_methods", "s4_methods",
            "doc_count", "doc_size", "src_count", "src_size", "data_count", "data_size",
            "testthat_count", "testthat_size",
        ),
        (),
    ),
    "ricecover": Source(
        f"{_RD}/causaldata/social_insure.csv", "causaldata_social_insure.csv",
        "bc7cc83701baa8067d3ef3ebd89e3ed3cc5332eda0dabc50d3a16ef635928c92",
        1410, 1378, "takeup_survey", 1,
        (
            "age", "agpop", "ricearea_2010", "male", "literacy", "default", "intensive",
            "risk_averse", "disaster_prob",
        ),
        ("default", "intensive",),
        ("village",),
    ),
    "househeat": Source(
        f"{_RD}/Ecdat/Heating.csv", "Ecdat_Heating.csv",
        "7922728e4661124d04848c4823cd5e7ec61884af0dae6126faeba1f23ad2b506",
        900, 900, "depvar", "gc",
        (
            "income", "agehed", "rooms", "region", "ic.gc", "ic.gr", "ic.ec", "ic.er", "ic.hp",
            "oc.gc", "oc.gr", "oc.ec", "oc.er", "oc.hp",
        ),
        ("region",),
    ),
    "azcare": Source(
        f"{_RD}/COUNT/azprocedure.csv", "COUNT_azprocedure.csv",
        "af1d761d35fab97ca93d977ddf84f7d0268ed0a819ed0c84a44a09cafb44460f",
        3589, 3589, "procedure", 1,
        ("sex", "admit", "age75", "hospital",),
        ("hospital",),
    ),
    "londontest": Source(
        f"{_RD}/mlmRev/Exam.csv", "mlmRev_Exam.csv",
        "9c87dc2a85401f0589bdb1c1e95049bd86648f80ab00c73b388f6b7079e711ac",
        4059, 4055, "above", True,
        ("schgend", "schavg", "vr", "intake", "standLRT", "sex",),
        ("schgend", "vr", "intake", "sex",),
        ("school",),
    ),
    "serialcomma": Source(
        f"{_RD}/fivethirtyeight/comma_survey.csv", "fivethirtyeight_comma_survey.csv",
        "47401e017c238204deb2f99a107fb470bc322529dbf9af8f4f85658d3855b08d",
        1129, 1016, "heard_oxford_comma", True,
        ("gender", "age", "education", "location",),
        ("gender", "age", "education", "location",),
    ),
    "forbesloss": Source(
        f"{_RD}/HSAUR/Forbes2000.csv", "HSAUR_Forbes2000.csv",
        "f3ea1add7d9d48464672918bc356941cea6114a4055450b5cc9825ed20148850",
        2000, 1995, "loss", True,
        ("country", "category", "sales", "assets", "marketvalue",),
        ("country", "category",),
    ),
    "beangrade": Source(
        f"{_RD}/bayesrules/coffee_ratings.csv", "bayesrules_coffee_ratings.csv",
        "a13ec17d34d879fa3f4995ca716747d6841310d4ce3c3df31ffca4e6c93eee13",
        1339, 975, "defects", True,
        (
            "country_of_origin", "number_of_bags", "species", "processing_method", "moisture",
            "altitude_mean_meters",
        ),
        ("country_of_origin", "species", "processing_method",),
        ("ownerkey",),
    ),
    "chicagostay": Source(
        f"{_RD}/bayesrules/airbnb.csv", "bayesrules_airbnb.csv",
        "a622376725953aef7fd3f82b1bc1a214ecf4bfcd9c38d35fd21aa3de7a11832d",
        1561, 1423, "room_type", "Entire home/apt",
        (
            "price", "reviews", "rating", "accommodates", "bedrooms", "minimum_stay",
            "district", "walk_score", "transit_score", "bike_score",
        ),
        ("district",),
        ("neighborhood",),
    ),
    "perthrain": Source(
        f"{_RD}/bayesrules/weather_perth.csv", "bayesrules_weather_perth.csv",
        "4f3aa83c4b736f5a0589f4b548316ec025ed589a6a8c801f012cd2cbc99696e5",
        1000, 995, "raintomorrow", "Yes",
        (
            "month", "mintemp", "maxtemp", "rainfall", "windgustdir", "windgustspeed",
            "winddir9am", "winddir3pm", "windspeed9am", "windspeed3pm", "humidity9am",
            "humidity3pm", "pressure9am", "pressure3pm", "temp9am", "temp3pm",
        ),
        ("month", "windgustdir", "winddir9am", "winddir3pm",),
        ("year",),
    ),
    "dutchgrade": Source(
        f"{_RD}/mlmRev/bdf.csv", "mlmRev_bdf.csv",
        "72bea64ea2a06d08c554aea4ff794fb5e9db2b4579a4f729203278a4d922eec6",
        2287, 2287, "repeated", True,
        (
            "IQ.verb", "IQ.perf", "sex", "ses", "denomina", "schoolSES", "mixedgra", "aritPRET",
            "langPRET", "classsiz",
        ),
        ("sex", "denomina", "mixedgra",),
        ("schoolNR",),
    ),
    "rosascorn": Source(
        f"{_RD}/agridat/lasrosas.corn.csv", "agridat_lasrosas.corn.csv",
        "6b22fac17e658e9760b14d4fd5ebc2cdf00c7d9790d5db16a035af28cae9a89a",
        3443, 3443, "harvest", True,
        ("year", "lat", "long", "nitro", "topo", "bv",),
        ("topo",),
        ("tile_lat", "tile_lon",),
    ),
    "ncaa": Source(
        f"{_RD}/fivethirtyeight/ncaa_w_bball_tourney.csv", "fivethirtyeight_ncaa_w_bball_tourney.csv",
        "5cffafd0daea80f672707676e6eff4ef92b33e3850e9e8b51507437a90e57a52",
        2092, 1536, "advance", True,
        ("year", "seed", "conf_w", "conf_l", "reg_w", "reg_l", "how_qual", "first_home_game",),
        ("how_qual", "first_home_game",),
        ("year",),
    ),
    "tortoise": Source(
        f"{_TT}/2026/2026-03-03/tortoise_body_condition_cleaned.csv", "2026-03-03_tortoise_body_condition_cleaned.csv",
        "75373c6e4f2298b66c1080173eeb9c65c2fc581639a6f1d31f39955df115136d",
        10174, 2139, "sex", "f",
        ("year", "season", "locality", "body_mass_grams", "straight_carapace_length_mm",),
        ("season", "locality",),
    ),
    "shiprain": Source(
        f"{_TT}/2026/2026-04-14/ships.csv", "2026-04-14_ships.csv",
        "ed4f1e78d34416cceb7c3cb4096f7870682e3ae04e8ca1b1d236e1b142aeb32e",
        12310, 7258, "wet", True,
        (
            "latitude", "lon", "wind_speed_class", "sea_state_class", "cloud_cover", "season",
            "year", "month",
        ),
        ("cloud_cover", "season",),
        ("year",),
    ),
    "townlevel": Source(
        f"{_TT}/2024/2024-01-23/english_education.csv", "2024-01-23_english_education.csv",
        "9f064f469226a9507e554231f3fad47b19fadebac7d889c042ae6765e598eca1",
        1104, 1100, "majority", True,
        (
            "population_2011", "rgn11nm", "coastal", "ttwa_classification", "job_density_flag",
            "income_flag", "university_flag", "level4qual_residents35_64_2011",
            "ks4_2012_2013_counts", "key_stage_2_attainment_school_year_2007_to_2008",
            "key_stage_4_attainment_school_year_2012_to_2013",
        ),
        (
            "rgn11nm", "coastal", "ttwa_classification", "job_density_flag", "income_flag",
            "university_flag", "level4qual_residents35_64_2011",
        ),
        ("ttwa11cd",),
    ),
    "latefiling": Source(
        f"{_TT}/2022/2022-06-28/paygap.csv", "2022-06-28_paygap.csv",
        "4c606b4562f13cea357bbafc8aebe23238a0cb9cefdae22464ec7362f22f4323",
        48711, 8000, "late", True,
        (
            "employer_size", "diff_mean_hourly_percent", "diff_median_hourly_percent",
            "male_bonus_percent", "female_bonus_percent", "female_lower_quartile",
            "female_lower_middle_quartile", "female_upper_middle_quartile",
            "female_top_quartile", "submitted_after_the_deadline",
        ),
        ("employer_size", "submitted_after_the_deadline",),
        ("postal",),
    ),
    "withdrawn": Source(
        f"{_TT}/2023/2023-03-14/drugs.csv", "2023-03-14_drugs.csv",
        "b6ef5c0df78d62f377433be33efa6da9de5df5a649936e4363262676ff9a07d3",
        1988, 1908, "authorisation_status", "withdrawn",
        (
            "category", "initial_day", "family", "generic", "biosimilar",
            "accelerated_assessment", "orphan_medicine",
        ),
        ("category", "family",),
        ("compound",),
    ),
    "sfi": Source(
        f"{_TT}/2026/2026-02-24/sfi_grants.csv", "2026-02-24_sfi_grants.csv",
        "417b7ed1c49be76e767f3f3a413ccd9d9cb33eacda25494d16946e35399b9064",
        7269, 5318, "large", True,
        ("start_day", "days", "programme_name", "title_length",),
        ("programme_name",),
        ("grant",),
    ),
    "stitching": Source(
        f"{_UCI}/597/data.csv", "uci597.csv",
        "2cd10add9f5a0f0ff79aec7a71e1a2f19c69a571b471c3b5a09189c6881321e1",
        1197, 1197, "met", True,
        (
            "day", "department", "team", "quarter", "targeted_productivity", "smv",
            "no_of_workers", "day_index",
        ),
        ("day", "department", "team", "quarter",),
        ("week",),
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


def _one(frame, *key):
    """Choose one representative independently of target values."""
    return frame.dropna(subset=list(key)).sample(
        frac=1., random_state=_SAMPLE_SEED).drop_duplicates(list(key))


def _norm(s):
    return s.str.strip().str.casefold().str.replace(r"\s+", " ", regex=True).replace("", np.nan)


def _late_filing(frame):
    # Link the same employer across two separate deadlines. Never use 2022
    # covariates, contemporary timestamps or information about later returns.
    past = frame.loc[frame.due_date.str.startswith("2018-")].copy()
    future = frame.loc[frame.due_date.str.startswith("2022-")]
    if not past.employer_id.is_unique or not future.employer_id.is_unique:
        raise ValueError("Duplicate employer within a year")
    submitted = pd.to_datetime(past.date_submitted, utc=True)
    past = past[submitted < pd.Timestamp("2019-01-01", tz="UTC")].copy()
    if not pd.to_datetime(future.date_submitted, utc=True).ge(pd.Timestamp("2021-01-01", tz="UTC")).all():
        raise ValueError("Unexpected overlap between reporting periods")
    past["late"] = past.employer_id.map(future.set_index("employer_id").submitted_after_the_deadline)
    past["postal"] = _norm(past.post_code).str.replace(" ", "", regex=False)
    return past


def _filter(task, df):
    if task == "crancheck":
        df = _one(df[df.status.eq(1)], "package")
        df["slow"] = df.check_time > 120
    elif task == "househeat":
        df = _one(df, "idcase")
    elif task == "londontest":
        df = _one(df, "school", "student")
        df["above"] = df.normexam >= 0
    elif task == "serialcomma":
        df = _one(df, "respondent_id")
    elif task == "forbesloss":
        df = _one(df.dropna(subset=["profits"]), "name")
        df["loss"] = df.profits < 0
    elif task == "beangrade":
        df = df[df.altitude_mean_meters.between(100, 3000) & df.number_of_bags.gt(0)
                & df.category_two_defects.notna()].copy()
        df["ownerkey"] = _norm(df.owner)
        df["defects"] = df.category_two_defects > 0
    elif task == "perthrain":
        # Discard both possible last days of a year, avoiding cross-year outcomes.
        df = df[df.day_of_year.lt(365)]
    elif task == "dutchgrade":
        df = _one(df.dropna(subset=["repeatgr"]), "pupilNR")
        df["repeated"] = df.repeatgr > 0
    elif task == "rosascorn":
        df = df.dropna(subset=["yield"]).copy()
        df["harvest"] = df["yield"] >= 80
        df["tile_lat"] = np.floor(df.lat*2000)
        df["tile_lon"] = np.floor(df.long*2000)
    elif task == "ncaa":
        # 64-team brackets only. The last year has conflicting finish and win flags.
        df = df[df.year.between(1994, 2017)].copy()
        if not df.tourney_w.eq(df.tourney_finish.ne("1st")).all():
            raise ValueError("Inconsistent NCAA label")
        df["advance"] = df.tourney_w
    elif task == "tortoise":
        df = df.sort_values("year", kind="stable").drop_duplicates("individual")
    elif task == "shiprain":
        df = df[df.precipitation.isin(["none", "showers", "rain", "snow showers",
                                       "continuous snow", "drizzle"])].copy()
        df["wet"] = df.precipitation.ne("none")
        df["lon"] = df.longitude.where(df.hemisphere.eq("E"), -df.longitude)
        df["year"] = df.date.str[:4].astype(int)
        df["month"] = df.date.str[5:7].astype(int)
    elif task == "townlevel":
        df = _one(df.dropna(subset=["level_3_at_age_18"]), "town11cd")
        df["majority"] = df.level_3_at_age_18 > 50
    elif task == "latefiling":
        df = _late_filing(df)
    elif task == "withdrawn":
        df = df[df.authorisation_status.isin(["authorised", "withdrawn"])].copy()
        date = pd.to_datetime(df.marketing_authorisation_date)
        df["initial_day"] = (date - pd.Timestamp("1970-01-01")).dt.days
        df["family"] = df.atc_code.str[0]
        df["compound"] = _norm(df.active_substance)
        df = _one(df.assign(medicine=_norm(df.medicine_name)), "medicine")
    elif task == "sfi":
        df = df[df.supplement.isna() & df.current_total_commitment.gt(0)].copy()
        df = _one(df.assign(topic=_norm(df.proposal_title)), "topic")
        start = pd.to_datetime(df.start_date)
        df["days"] = (pd.to_datetime(df.end_date)-start).dt.days
        df["start_day"] = (start - pd.Timestamp("1970-01-01")).dt.days
        df["title_length"] = df.topic.str.len()
        df["grant"] = _norm(df.proposal_id).str.split().str[0]
        df["large"] = df.current_total_commitment >= 100000
        df = df[df.days.gt(0)]
    elif task == "stitching":
        dates = pd.to_datetime(df.date, format="%m/%d/%Y")
        df["week"] = dates.dt.isocalendar().week.astype(int)
        df["day_index"] = dates.dt.dayofyear
        df["department"] = _norm(df.department)
        df["met"] = df.actual_productivity >= df.targeted_productivity
    return df


def _prepare(task):
    s = _SOURCES[task]
    frame = _filter(task, _read(s))
    fields = list(dict.fromkeys((s.label, *s.features, *s.key)))
    frame = frame[fields].dropna()
    if len(frame) > _CAP:
        frame = frame.sample(n=_CAP, random_state=_SAMPLE_SEED)
    values = frame.pop(s.label)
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
    if x.shape[1] >= 100 or not np.isfinite(x).all():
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
