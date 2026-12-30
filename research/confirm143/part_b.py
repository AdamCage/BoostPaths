"""Independent public sources for panel 143B. No model fitting."""
import hashlib
from io import BytesIO
from pathlib import Path
import tempfile
from urllib.request import urlopen

import numpy as np
import pandas as pd

from research.holdout131.panel import Design, Source, _design

SEEDS = (143011, 143012, 143013)
_SEED = 143000
_CAP = 10000
_CACHE = Path(__file__).resolve().parents[2] / "outputs/confirm143/b"
_TT = ("https://raw.githubusercontent.com/rfordatascience/tidytuesday/"
       "16d1730d725ebda7d60573a4732284675c8b2447/data")
_FIVE = ("https://raw.githubusercontent.com/fivethirtyeight/data/"
         "fcf572c4fba05a42f1f34f415bd5e6dc389efd68")

_SOURCES = {
    "pressure": Source(
        _FIVE + "/masculinity-survey/raw-responses.csv",
        "538_raw-responses.csv", "9946ff33ae6b798b828f2098f4695bb053d379066be53b04dabb370bec3a17bb",
        1615, 1572, "q0005", 'Yes',
        ('age3', 'educ4', 'kids', 'q0035', 'q0009'),
        ('age3', 'educ4', 'kids', 'q0035', 'q0009'), ()),
    "rarevote": Source(
        _FIVE + "/non-voters/nonvoters_data.csv",
        "538_nonvoters_data.csv", "c3a8e5b5a2a82e137f60a63c073326f642a7794c91d8e56fc63195efcf0098f8",
        5836, 5836, "voter_category", 'rarely/never',
        ('ppage', 'educ', 'race', 'gender', 'income_cat'),
        ('educ', 'race', 'gender', 'income_cat'), ()),
    "cetastatus": Source(
        _TT + "/2018/2018-12-18/allCetaceanData.csv",
        "2018-12-18_allCetaceanData.csv", "c0de0eb200a5f0c68834747dbfa2c6e83ca5a8577354f8b66c14c3e1e3352616",
        2194, 698, "status", 'Alive',
        ('species', 'sex', 'acquisition', 'entry_year', 'entry_month'),
        ('species', 'sex', 'acquisition'), ('location',)),
    "parkminor": Source(
        _TT + "/2019/2019-09-10/saferparks.csv",
        "2019-09-10_saferparks.csv", "29204c6eeda2c18084c69666cab5003e8aaa32206733864f21f2c693a0f7236b",
        8351, 5647, "minor", True,
        ("year", "month", "weekday", "gender", "acc_state", "bus_type", "device_category"),
        ("gender", "acc_state", "bus_type", "device_category"), ("acc_state", "city")),
    "schoolmmr": Source(
        _TT + "/2020/2020-02-25/measles.csv",
        "2020-02-25_measles.csv", "37449ff8b6e90b3b2fc2bbca8e4620eb19912cbcf5edbfd29cdab207c59ab2d6",
        66113, 10000, "complete", True,
        ('state', 'type', 'enroll', 'lat', 'lng'),
        ('state', 'type'), ('state', 'county')),
    "tourfrance": Source(
        _TT + "/2020/2020-04-07/tdf_stages.csv",
        "2020-04-07_tdf_stages.csv", "899e7b2ad707642fe8232f6068bb95a4aaa4b2412ec76839116b0903add07924",
        2236, 2145, "Winner_Country", 'FRA',
        ('edition', 'stage_no', 'Distance', 'discipline', 'loop'),
        ('discipline',), ('edition',)),
    "tatebuy": Source(
        _TT + "/2021/2021-01-12/artwork.csv",
        "2021-01-12_artwork.csv", "cefb2cfe8658ac2d9b0d7249a61e806ceb1679abe249bbb694ce87487f194deb",
        69201, 10000, "route", 'Purchased',
        ('year', 'width', 'height', 'paper', 'canvas'),
        (), ('artistId',)),
    "lakecatch": Source(
        _TT + "/2021/2021-06-08/fishing.csv",
        "2021-06-08_fishing.csv", "fcf92f072df2e4d1f8041857a016cc9c9e225c1c310cbe5f154443ad3b7fede2",
        65706, 10000, "landed", True,
        ('year', 'lake', 'species', 'region'),
        ('lake', 'species', 'region'), ('lake', 'species')),
    "weighin": Source(
        _TT + "/2021/2021-10-19/pumpkins.csv",
        "2021-10-19_pumpkins.csv", "a188b6434831a5145619bed8cf1f29eff6fde26a898a1d0b329bfd72eaf36454",
        28065, 2483, "heavier", True,
        ('season', 'crop', 'ott', 'country', 'selfed'),
        ('crop', 'country'), ('gpc_site',)),
    "trail100": Source(
        _TT + "/2021/2021-10-26/race.csv",
        "2021-10-26_race.csv", "199dbe4732ae827c7371189feffd270581233a3ebe5ba96da3d8a9bd2dd857f1",
        1207, 1126, "hundred", True,
        ('year', 'month', 'country', 'elevation_gain', 'elevation_loss', 'aid_stations'),
        ('country',), ('race_event',)),
    "cocoascore": Source(
        _TT + "/2022/2022-01-18/chocolate.csv",
        "2022-01-18_chocolate.csv", "356e2639eccb6859407a1202c15e1e444cf5c22e0da128c889824cfcb647127d",
        2530, 1243, "favorable", True,
        ('review_date', 'cocoa', 'ingredients', 'company_location', 'local'),
        ('ingredients', 'company_location'), ('maker',)),
    "aircredit": Source(
        _TT + "/2022/2022-02-08/airmen.csv",
        "2022-02-08_airmen.csv", "859f5d0c436737a1df5485d4cc9680e2f1c51ee3767de886eea195e4245d0732",
        1006, 976, "credited", True,
        ('graduated', 'rank_at_graduation', 'graduated_from', 'pilot_type', 'state'),
        ('rank_at_graduation', 'graduated_from', 'pilot_type', 'state'), ('graduation_date',)),
    "yarnwash": Source(
        _TT + "/2022/2022-10-11/yarn.csv",
        "2022-10-11_yarn.csv", "7c1fba73c11908f6ce39ed08b331814955cf45e2cfa8d655d55fac287974ce69",
        100000, 10000, "machine_washable", True,
        ('grams', 'yardage', 'min_gauge', 'gauge_divisor', 'yarn_weight_name'),
        ('yarn_weight_name',), ('company',)),
    "cuphome": Source(
        _TT + "/2022/2022-11-29/wcmatches.csv",
        "2022-11-29_wcmatches.csv", "14582a1c1ecab922c1d3fd6382cd12270d12ecc5c7474c944d280de147c14a3f",
        900, 900, "outcome", 'H',
        ('year', 'stage', 'month', 'dayofweek', 'host_home', 'host_away'),
        ('stage', 'month', 'dayofweek'), ('year',)),
    "plbooks": Source(
        _TT + "/2023/2023-03-21/languages.csv",
        "2023-03-21_languages.csv", "a76933d0078a85f4d503bce55ad832d855752940aec903ea0eba16e7f8ddcaae",
        4303, 928, "published", True,
        ('appeared', 'wikipedia_created', 'wikipedia_daily_page_views', 'wikipedia_backlinks_count', 'wikipedia_revision_count'),
        (), ()),
    "fedawards": Source(
        _TT + "/2023/2023-10-03/grants.csv",
        "2023-10-03_grants.csv", "3b90c8a3dce6620720c4eba48e08586c0f8e44ab86be05477f4f65b0786d4932",
        74669, 10000, "multiple", True,
        ('agency', 'estimated_funding', 'opened', 'window', 'title_length'),
        ('agency',), ('title',)),
    "swimtest": Source(
        _TT + "/2025/2025-05-20/water_quality.csv",
        "2025-05-20_water_quality.csv", "bb3ab0defb807b29be500678e8ecde7fe79e90b509c87a61f6427db84638c199",
        123530, 10000, "detected", True,
        ('year', 'month', 'latitude', 'longitude', 'water_temperature_c', 'conductivity_ms_cm'),
        (), ('latitude', 'longitude')),
}


def tasks():
    return list(_SOURCES)


def categorical_tasks():
    return [task for task in tasks() if _SOURCES[task].categorical]


def metadata(task):
    s = _SOURCES[task]
    return dict(rows=s.rows, features=len(s.features), categories=len(s.categorical))


def _read(task):
    s = _SOURCES[task]
    path = _CACHE/s.file
    cached = path.is_file()
    if cached:
        raw = path.read_bytes()
    else:
        with urlopen(s.url, timeout=120) as feed:
            raw = feed.read()
    if hashlib.sha256(raw).hexdigest() != s.sha256:
        raise ValueError(f"{path}: SHA256 mismatch")
    if not cached:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            temp.write(raw)
        Path(temp.name).replace(path)
    frame = pd.read_csv(BytesIO(raw), encoding="latin1" if task in ("cetastatus", "parkminor") else "utf-8",
                        low_memory=False)
    if len(frame) != s.raw_rows:
        raise ValueError(f"{path}: unexpected row count")
    return frame


def _one(df, *key):
    return df.dropna(subset=list(key)).sample(frac=1., random_state=_SEED).drop_duplicates(list(key))


def _clean(s):
    return s.str.strip().str.casefold().str.replace(r"\s+", " ", regex=True).replace("", np.nan)


def _filter(task, df):
    if task == "pressure":
        df = df[df.q0005.isin(["Yes", "No"]) & df.q0009.ne("No answer")]
    elif task == "rarevote":
        df = _one(df, "RespId")
    elif task == "cetastatus":
        df = df[df.status.isin(["Alive", "Died"]) & df.sex.isin(["M", "F"]) &
                df.acquisition.isin(["Born", "Rescue", "Capture"])].copy()
        df["animal"] = df.id.str.split(",").str[0].str.strip()
        df["location"] = _clean(df.originLocation).replace("unknown", np.nan)
        date = pd.to_datetime(df.entryDate, errors="coerce")
        df["entry_year"], df["entry_month"] = date.dt.year, date.dt.month
        df = _one(df, "animal")
    elif task == "parkminor":
        df = df[df.num_injured.eq(1) & df.age_youngest.between(1, 99)].copy()
        df["minor"] = df.age_youngest.lt(18)
        date = pd.to_datetime(df.acc_date, format="%m/%d/%Y", errors="coerce")
        df["year"], df["month"], df["weekday"] = date.dt.year, date.dt.month, date.dt.day_of_week
        df["city"] = _clean(df.acc_city)
        df["gender"] = df.gender.str.upper()
        df = df[df.gender.isin(["F", "M"])]
    elif task == "schoolmmr":
        df = df[df.mmr.between(0, 100) & df.enroll.gt(0)].copy()
        df["complete"] = df.mmr.eq(100)
        df["county"] = _clean(df.county)
        df = _one(df, "lat", "lng")
    elif task == "tourfrance":
        df["discipline"] = _clean(df.Type)
        df = df[df.discipline.ne("team time trial") & df.Distance.gt(0)].copy()
        df["edition"] = pd.to_datetime(df.Date).dt.year
        df["stage_no"] = df.Stage.str.extract(r"(\d+)")[0].fillna("0").astype(int)
        df["loop"] = _clean(df.Origin).eq(_clean(df.Destination))
        df = _one(df, "edition", "Stage")
    elif task == "tatebuy":
        df["route"] = df.creditLine.str.split().str[0]
        df = df[df.route.isin(["Purchased", "Presented"]) & df.width.gt(0) &
                df.height.gt(0) & df.medium.notna()].copy()
        df["paper"] = df.medium.str.contains(r"\bpaper\b", case=False)
        df["canvas"] = df.medium.str.contains(r"\bcanvas\b", case=False)
    elif task == "lakecatch":
        df = df[~df.region.str.contains("total", case=False) & df["values"].ge(0)].copy()
        df["landed"] = df["values"].gt(0)
        df["species"] = _clean(df.species).replace({"amercian eel":"american eel"})
        df = _one(df, "lake", "species", "year", "region")
    elif task == "weighin":
        for key in ["weight_lbs", "est_weight", "ott"]:
            df[key] = pd.to_numeric(df[key].astype(str).str.replace(",", "", regex=False), errors="coerce")
        df = df[df.weight_lbs.gt(0) & df.est_weight.gt(0) & df.ott.gt(0) &
                df.country.isin(["United States", "Canada"]) & df.pollinator_father.notna()].copy()
        df["heavier"] = df.weight_lbs > df.est_weight
        df["season"] = df.id.str[:4].astype(int)
        df["crop"] = df.id.str[-1]
        df["selfed"] = _clean(df.pollinator_father).eq("self")
        df["grower"] = _clean(df.grower_name)
        df = _one(df, "grower")
    elif task == "trail100":
        df = df[df.distance.gt(0) & df.elevation_gain.gt(0) & df.elevation_loss.lt(0)].copy()
        date = pd.to_datetime(df.date)
        df["year"], df["month"] = date.dt.year, date.dt.month
        df["hundred"] = df.distance.ge(160.9344)
        df["race_event"] = _clean(df.event)
        df = _one(df, "race_year_id")
    elif task == "cocoascore":
        df = df[df.rating.between(1, 5) & df.country_of_bean_origin.notna()].copy()
        df["favorable"] = df.rating.gt(3.)
        df["cocoa"] = pd.to_numeric(df.cocoa_percent.str.rstrip("%"))
        df["local"] = _clean(df.country_of_bean_origin).eq(_clean(df.company_location))
        df["maker"] = _clean(df.company_manufacturer)
    elif task == "aircredit":
        df = _one(df, "name")
        df = df[df.number_of_aerial_victory_credits.notna()].copy()
        df["credited"] = df.number_of_aerial_victory_credits.gt(0)
        df["graduated"] = (pd.to_datetime(df.graduation_date, utc=True)
                           - pd.Timestamp("1900-01-01", tz="UTC")).dt.days
        df["pilot_type"] = df.pilot_type.replace("Liason pilot", "Liaison pilot")
        df["rank_at_graduation"] = df.rank_at_graduation.replace("Captain", "Capt")
    elif task == "yarnwash":
        df = df[df.grams.gt(0) & df.yardage.gt(0) & df.min_gauge.gt(0)].copy()
        df["company"] = _clean(df.yarn_company_name)
    elif task == "cuphome":
        df["stage"] = _clean(df.stage)
        df["host_home"] = df.home_team.eq(df.country)
        df["host_away"] = df.away_team.eq(df.country)
    elif task == "plbooks":
        df = _one(df[df.book_count.ge(0) & df.type.eq("pl")], "wikipedia_page_id")
        df["published"] = df.book_count.gt(0)
    elif task == "fedawards":
        count = pd.to_numeric(df.expected_number_of_awards, errors="coerce")
        df["multiple"] = count.gt(1.)
        df = df[df.estimated_funding.gt(0) & count.ge(1.) & df.agency_code.notna()].copy()
        agency = df.agency_code.str.split("-").str[0]
        codes = "HHS DOI DOS DOD USDOJ USAID USDA DOE ED NASA DHS EPA DOC DOT NSF DOL NEH HUD SBA NEA"
        df["agency"] = agency.where(agency.isin(codes.split()), "Other")
        date = pd.to_datetime(df.posted_date)
        df["opened"] = (date-pd.Timestamp("1970-01-01")).dt.days
        df["window"] = (pd.to_datetime(df.close_date)-date).dt.days
        df["title"] = _clean(df.opportunity_title)
        df["title_length"] = df.title.str.len()
        df = _one(df[df.window.gt(0)], "opportunity_number")
    elif task == "swimtest":
        df = df[df.enterococci_cfu_100ml.ge(0) & df.water_temperature_c.between(1, 40)
                & df.conductivity_ms_cm.between(1, 100000)].copy()
        date = pd.to_datetime(df.date)
        df["year"], df["month"] = date.dt.year, date.dt.month
        df["detected"] = df.enterococci_cfu_100ml.gt(0)
        df = _one(df, "swim_site", "date")
    else:
        raise KeyError(task)
    return df


def _prepare(task):
    s = _SOURCES[task]
    data = _filter(task, _read(task))
    frame = data[list(dict.fromkeys((s.label, *s.features, *s.key)))].dropna()
    # Avoid merging almost every source group through a few common profiles.
    # Take one random, label-blind representative in these five sources.
    if task in ("cetastatus", "parkminor", "weighin", "cocoascore", "yarnwash"):
        frame = _one(frame, *s.features)
    if len(frame) > _CAP:
        frame = frame.sample(n=_CAP, random_state=_SEED)
    y = frame.pop(s.label).eq(s.positive).to_numpy(dtype=np.int8)
    for name in s.features:
        if name in s.categorical:
            frame[name] = frame[name].astype(str).str.strip().astype(object)
        else:
            frame[name] = frame[name].astype(np.float64)
    objects = pd.MultiIndex.from_frame(frame[list(s.key)]) if s.key else None
    return frame[list(s.features)], y, objects


def load_design(task: str, seed: int) -> Design:
    s = _SOURCES[task]
    frame, y, obj = _prepare(task)
    if len(frame) != s.rows:
        raise ValueError(f"{task}: unexpected filtered size")
    return _design(frame, y, [s.features.index(k) for k in s.categorical], seed, obj)


def load_split(task, seed):
    d = load_design(task, seed)
    return d.x, d.y, d.test, d.yt


def load_groups(task, seed):
    return load_design(task, seed).groups


def load_native(task, seed):
    d = load_design(task, seed)
    return d.native_train, d.y, d.native_test, d.yt, d.cat_features

