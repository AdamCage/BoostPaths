"""Public observations for 100. No model fits, scoring or use of experiment results."""

from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
import tempfile
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

from research.hybrid071.data import _partition, _profile_keys


_CACHE = Path(__file__).resolve().parents[2] / "outputs/holdout100"
_SAMPLE_SEED = 100000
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
    label: str
    positive: int | bool | str
    features: tuple[str, ...]
    categorical: tuple[str, ...]
    rows: int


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
    "orbital": Source(
        f"{_TT}/2019/2019-01-15/launches.csv",
        "launches.csv", "0c98c503e3f91d8c1ef699c9cb3847eb8f85c4d7cb730e30aeedf8b6877eb2bb",
        "category", "F",
        ("launch_year", "month", "agency_type", "state_code",),
        ("agency_type", "state_code",), 5048,
    ),
    "strike": Source(
        f"{_TT}/2019/2019-07-23/wildlife_impacts.csv",
        "wildlife_impacts.csv", "a273100bd59666c2a2c64e921ddc44dd8b413ce3977f831cbfaed6251c19870c",
        "damage", "damage_yes",
        (
            "incident_year", "incident_month", "num_engs", "height", "speed", "phase_of_flt",
            "time_of_day", "sky",
        ),
        ("phase_of_flt", "time_of_day", "sky",), 20000,
    ),
    "summit": Source(
        f"{_TT}/2020/2020-09-22/expeditions.csv",
        "expeditions.csv", "659707e69944c8f1f0687135cc9c99778b9b13a75e35e9ba6123364aab35ef78",
        "termination_reason", "Success (main peak)",
        ("year", "season", "members", "hired_staff",),
        ("season",), 3301,
    ),
    "furniture": Source(
        f"{_TT}/2020/2020-11-03/ikea.csv",
        "ikea.csv", "7ae332a5b8452f558df5360292327dce03ffe63ba261c3812a8c4c53d27acf57",
        "other_colors", "Yes",
        ("category", "price", "depth", "height", "width",),
        ("category",), 237,
    ),
    "waterpoint": Source(
        f"{_TT}/2021/2021-05-04/water.csv",
        "water.csv", "1e5e57d5b0957ef5a3818299bdb1e8e7cb1e447eb68dbd0652a562b7349c38f4",
        "status_id", "y",
        (
            "lat_deg", "lon_deg", "water_source", "water_tech", "facility_type", "country_name",
            "install_year", "report_year",
        ),
        ("water_source", "water_tech", "facility_type", "country_name",), 20000,
    ),
    "firebrigade": Source(
        f"{_TT}/2021/2021-06-29/animal_rescues.csv",
        "animal_rescues.csv", "3b7fa5d1ae10243181ef56468bf7dd503024a7ac233576e50a86c535f0707c31",
        "animal_group_parent", "Cat",
        (
            "cal_year", "month", "hour", "originof_call", "property_category", "easting_rounded",
            "northing_rounded",
        ),
        ("originof_call", "property_category",), 6740,
    ),
    "museum": Source(
        f"{_TT}/2022/2022-11-22/museums.csv",
        "museums.csv", "05dacc480956392b3382fb216ec8f41b6fccecb0f93af3794858014257feffd7",
        "Accreditation", "Accredited",
        ("Latitude", "Longitude", "Governance", "Size", "Area_Deprivation_index",),
        ("Governance", "Size",), 3134,
    ),
    "elevator": Source(
        f"{_TT}/2022/2022-12-06/elevators.csv",
        "elevators.csv", "6be63cb3c20ef3682143ab7c8a125bf6a7011673d056a55ae7536c3410a7917a",
        "Device Type", "Freight (F)",
        ("Borough", "DV_SPEED_FPM", "DV_CAPACITY_LBS", "DV_MACHINE_TYPE", "DV_MODE_OPERATION",),
        ("Borough", "DV_MACHINE_TYPE", "DV_MODE_OPERATION",), 18302,
    ),
    "tornado": Source(
        f"{_TT}/2023/2023-05-16/tornados.csv",
        "tornados.csv", "aa14d5b76953d9b077deb9927059edeca966d9e6dcb25a5aacbc0023768e538c",
        "inj", ">0",
        ("yr", "mo", "hour", "slat", "slon", "len", "wid",),
        (), 12458,
    ),
    "lichess": Source(
        f"{_TT}/2024/2024-10-01/chess.csv",
        "chess.csv", "3d2b0f197462074259aca0ba2e9435cf0a74641ff34944c90f34ba476b91e4c7",
        "winner", "white",
        ("rated", "white_rating", "black_rating", "minutes", "increment",),
        (), 1255,
    ),
    "palmfruit": Source(
        f"{_TT}/2025/2025-03-18/palmtrees.csv",
        "palmtrees.csv", "16f3de08754c32b111aaff44a27034344ee3565befb01483cf80eb1003611cee",
        "conspicuousness", "conspicuous",
        (
            "max_stem_height_m", "max_stem_dia_cm", "average_fruit_length_cm",
            "average_fruit_width_cm", "fruit_shape",
        ),
        ("fruit_shape",), 1111,
    ),
    "junction": Source(
        f"{_TT}/2025/2025-12-16/roundabouts_clean.csv",
        "roundabouts_clean.csv", "716a52bf0ec9155a06bf8565fb2e9c8a37f6478a5cb4b91f7d9233bea7731fad",
        "lane_type", "multilane",
        ("lat", "long", "year_completed", "approaches", "driveways", "functional_class",),
        ("functional_class",), 10558,
    ),
    "fixit": Source(
        f"{_TT}/2026/2026-04-07/repairs.csv",
        "repairs.csv", "87cb126f2ba5e68938ce66fe95775bf15c69a50958c41ded19d3946d9a5f94b8",
        "repaired", "yes",
        ("year", "month", "country", "category", "estimated_year_of_production",),
        ("country", "category",), 4552,
    ),
    "baltbridge": Source(
        f"{_TT}/2018/2018-11-27/baltimore_bridges.csv",
        "baltimore_bridges.csv", "cc7e3c84285b647d08decb81537679260f2f42ffde19d8f1c84ac3ea682c794a",
        "bridge_condition", "Good",
        ("lat", "long", "county", "yr_built", "avg_daily_traffic", "owner",),
        ("county", "owner",), 1815,
    ),
    "doctors": Source(
        f"{_UCI}/936/data.csv",
        "uci936.csv", "cfb2663734619366c85634a8c8356521f6efc29291c2bff0fab2d6e460d3cc58",
        "Number_of_Doctors_Visited", 3,
        (
            "Physical_Health", "Mental_Health", "Dental_Health", "Employment",
            "Stress_Keeps_Patient_from_Sleeping", "Medication_Keeps_Patient_from_Sleeping",
            "Pain_Keeps_Patient_from_Sleeping", "Bathroom_Needs_Keeps_Patient_from_Sleeping",
            "Trouble_Sleeping", "Prescription_Sleep_Medication", "Race", "Gender",
        ),
        ("Employment", "Race", "Gender",), 696,
    ),
    "thermogram": Source(
        f"{_UCI}/925/data.csv",
        "uci925.csv", "b25616c9f67e3a60b853fdce8532cab926ca7cb649c6b89bc9e1f1255d0f0a14",
        "aveOralM", ">=37.5",
        (
            "Gender", "Age", "Ethnicity", "T_atm", "Humidity", "Distance", "T_offset1", "Max1R13_1",
            "Max1L13_1", "aveAllR13_1", "aveAllL13_1", "T_RC1", "T_RC_Dry1", "T_RC_Wet1", "T_RC_Max1",
            "T_LC1", "T_LC_Dry1", "T_LC_Wet1", "T_LC_Max1", "RCC1", "LCC1", "canthiMax1",
            "canthi4Max1", "T_FHCC1", "T_FHRC1", "T_FHLC1", "T_FHBC1", "T_FHTC1", "T_FH_Max1",
            "T_FHC_Max1", "T_Max1", "T_OR1", "T_OR_Max1",
        ),
        ("Gender", "Age", "Ethnicity",), 1018,
    ),
    "mathe": Source(
        f"{_UCI}/1031/dataset+for+assessing+mathematics+learning+in+higher+education.zip",
        "uci1031.zip", "403752d2bb708264ff6b62e5c281566ab196435a68d145de25c86432c1781e7a",
        "Type of Answer", 1,
        ("Student Country", "Question Level", "Topic", "Subtopic",),
        ("Student Country", "Question Level", "Topic", "Subtopic",), 214,
    ),
    "monica": Source(
        f"{_RD}/DAAG/monica.csv",
        "DAAG_monica.csv", "6320f83611748d9d39c3177120e0e8859790a8398d379a480f28da24f0baee85",
        "outcome", "dead",
        (
            "age", "sex", "yronset", "premi", "smstat", "diabetes", "highbp", "hichol", "angina",
            "stroke",
        ),
        ("sex", "premi", "smstat", "diabetes", "highbp", "hichol", "angina", "stroke",), 4889,
    ),
    "toronto": Source(
        f"{_RD}/carData/Arrests.csv",
        "carData_Arrests.csv", "c6982b28e80bf1acc1c77e6ea2614e20671e169381655d39a34e0cf788591720",
        "released", "Yes",
        ("colour", "year", "age", "sex", "employed", "citizen", "checks",),
        ("colour", "sex", "employed", "citizen",), 5226,
    ),
    "mplsstops": Source(
        f"{_RD}/carData/MplsStops.csv",
        "carData_MplsStops.csv", "ae1c24a80a2c407eaa3c4e8afe4bb40dc59af351e0ebe44deb842cb2403316a7",
        "personSearch", "YES",
        ("month", "hour", "problem", "preRace", "policePrecinct",),
        ("problem", "preRace", "policePrecinct",), 20000,
    ),
    "flscreen": Source(
        f"{_RD}/crimedatasets/crimOffenders_df.csv",
        "crimedatasets_crimOffenders_df.csv", "4851da095d9a87e509291c56d85ca866315fa3347b7d03e42d0ed5ede876eafc",
        "two_year_recid", "Yes",
        (
            "age", "juv_fel_count", "juv_misd_count", "juv_other_count", "priors_count", "sex",
            "race",
        ),
        ("sex", "race",), 5855,
    ),
    "rotterdam": Source(
        f"{_RD}/survival/rotterdam.csv",
        "survival_rotterdam.csv", "62703670d3be5d49c5476fb7131b020bdca9f1c25bb4522fd6abe8f9dab61f1b",
        "chemo", 1,
        ("year", "age", "meno", "size", "grade", "nodes", "pgr", "er",),
        ("size",), 2982,
    ),
    "ahcavote": Source(
        f"{_RD}/Stat2Data/AHCAvote2017.csv",
        "Stat2Data_AHCAvote2017.csv", "7ea2a42930e74a43d4ccafbd9ccdb58a15cdeabd61aa194ee2f015f9aa1c68b9",
        "AHCAvote", 1,
        ("Party", "uni2013", "uni2015", "Trump",),
        ("Party",), 430,
    ),
    "milwaukee": Source(
        f"{_RD}/wooldridge/voucher.csv",
        "wooldridge_voucher.csv", "d6b878f4043bdb3ec584352d8a4ecf1b7f481ad9e8eac44a5dd6c651efcc4546",
        "choice", 1,
        ("black", "hispanic", "female", "appyear", "mnce90",),
        (), 328,
    ),
    "framing": Source(
        f"{_RD}/mediation/framing.csv",
        "mediation_framing.csv", "15afc45d23909f5f733f68be4dba4dd9b73d37dc427661f230f8ca2a63fc23bb",
        "cong_mesg", 1,
        ("cond", "age", "educ", "gender", "income",),
        ("cond", "educ", "gender",), 265,
    ),
    "perinatal": Source(
        f"{_RD}/KMsurv/bfeed.csv",
        "KMsurv_bfeed.csv", "6f132ba187bc3e3c7c7b6bc1994b8e6afcaad196af4429a7f8071faf022ec203",
        "smoke", 1,
        ("race", "poverty", "agemth", "ybirth", "yschool", "pc3mth",),
        ("race",), 927,
    ),
}


def tasks() -> list[str]:
    return list(_SOURCES)


def categorical_tasks() -> list[str]:
    return [k for k, s in _SOURCES.items() if s.categorical]


def metadata(task: str) -> dict[str, int]:
    source = _SOURCES[task]
    return {"rows": source.rows, "features": len(source.features), "categories": len(source.categorical)}


def _bytes(source: Source) -> bytes:
    path = _CACHE / source.file
    download = not path.is_file()
    if download:
        with urlopen(source.url, timeout=120) as feed:
            raw = feed.read()
    else:
        raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != source.sha256:
        raise ValueError(f"{path}: SHA256 mismatch")
    if download:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            temp.write(raw)
        Path(temp.name).replace(path)
    return raw


def _read(source: Source) -> pd.DataFrame:
    raw = io.BytesIO(_bytes(source))
    if source.file == "uci1031.zip":
        return pd.read_csv(raw, compression="zip", sep=";", encoding="cp1252")
    encoding = "latin1" if source.file == "palmtrees.csv" else "utf8"
    return pd.read_csv(raw, encoding=encoding, low_memory=False)


def _one(frame, *keys):
    """Choose one representative per observed key independently of label values."""
    cols = list(keys)
    return frame.dropna(subset=cols).sample(frac=1, random_state=_SAMPLE_SEED).drop_duplicates(cols)


def _locations(frame, lat, lon, digits):
    return _one(frame.assign(_lat=frame[lat].round(digits), _lon=frame[lon].round(digits)),
                "_lat", "_lon")


def _games(frame):
    # A player may appear on either side. Use a single shared set of players.
    games = _one(frame, "game_id").dropna(subset=["white_id", "black_id"])
    kept, seen = [], set()
    for i, left, right in zip(games.index, games.white_id, games.black_id):
        left, right = left.casefold().strip(), right.casefold().strip()
        if left and right and left != right and left not in seen and right not in seen:
            kept.append(i)
            seen.update((left, right))
    return games.loc[kept].copy()


def _filter(task, df):
    if task == "orbital":
        df = _one(df, "launch_date")
        df["month"] = pd.to_datetime(df.launch_date).dt.month
    elif task == "strike":
        df = _one(df[df.airport_id != "ZZZZ"], "airport_id", "incident_date")
        df = df[df.damage.isin(["N", "M", "S", "D"])]
    elif task == "summit":
        df = _one(_one(df, "expedition_id"), "peak_id", "year", "season")
        df = df[~df.termination_reason.isin(["Success (claimed)", "Unknown", "Attempt rumoured"])]
    elif task == "furniture":
        df = _one(_one(df, "item_id"), "name")
    elif task == "waterpoint":
        df = _locations(_one(df, "row_id"), "lat_deg", "lon_deg", 2)
        df["report_year"] = pd.to_datetime(df.report_date, format="%m/%d/%Y", errors="coerce").dt.year
        df = df[df.status_id.isin(["y", "n"]) & df.install_year.between(1900, df.report_year)]
    elif task == "firebrigade":
        df = _one(df, "easting_rounded", "northing_rounded")
        date = pd.to_datetime(df.date_time_of_call, format="%d/%m/%Y %H:%M", errors="coerce")
        df["month"], df["hour"] = date.dt.month, date.dt.hour
    elif task == "museum":
        df = _one(df[df.Year_closed == "9999:9999"], "Postcode")
        df = _locations(df, "Latitude", "Longitude", 4)
    elif task == "elevator":
        df = _one(df[df["Device Type"].isin(["Freight (F)", "Passenger Elevator (P)"])], "BIN")
        for col in ("DV_SPEED_FPM", "DV_CAPACITY_LBS"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df[df.DV_SPEED_FPM.between(1, 4000) & df.DV_CAPACITY_LBS.between(100, 100000)]
    elif task == "tornado":
        df = _one(df, "date")
        df["hour"] = pd.to_numeric(df.time.str[:2], errors="coerce")
        df = df[df.hour.between(0, 23) & df.inj.ge(0) & df.slat.gt(0) & df.slon.lt(0)]
    elif task == "lichess":
        df = _games(df)
        limits = df.time_increment.str.split("+", expand=True, regex=False)
        df["minutes"], df["increment"] = pd.to_numeric(limits[0]), pd.to_numeric(limits[1])
        df = df[df.winner.isin(["white", "black"])]
    elif task == "palmfruit":
        df = _one(df, "spec_name")
    elif task == "junction":
        # The publisher notes the swapped coordinate names for this specific snapshot.
        df = df.rename(columns={"lat": "long", "long": "lat"})
        df = df[(df.status == "Existing") & (df.type == "Roundabout")
                & df.year_completed.between(1900, 2025) & df.approaches.gt(0)]
        df = _locations(df, "lat", "long", 3)
        df = df[df.lane_type.str.startswith(("Single", "Multilane"), na=False)]
    elif task == "fixit":
        df = _one(_one(df, "repair_id"), "repair_cafe_number", "repair_date")
        date = pd.to_datetime(df.repair_date)
        df["year"], df["month"] = date.dt.year, date.dt.month
        df = df[df.repaired.isin(["yes", "no"])
                & df.estimated_year_of_production.between(1900, df.year)]
    elif task == "baltbridge":
        df = _locations(df, "lat", "long", 3)
    elif task == "doctors":
        df = df.replace(-1, np.nan)
    elif task == "thermogram":
        df = _one(df, "SubjectID")
    elif task == "mathe":
        df = _one(_one(df, "Student ID"), "Question ID")
    elif task == "monica":
        df = df.replace("nk", np.nan)
    elif task == "mplsstops":
        df = _one(df, "idNum")
        date = pd.to_datetime(df.date, utc=True)
        df["month"], df["hour"] = date.dt.month, date.dt.hour
    elif task == "rotterdam":
        df = _one(df, "pid")
    elif task == "ahcavote":
        df = _one(df, "Dist")
    elif task == "milwaukee":
        df = _one(df, "studyid")
    return df


def _prepare(task):
    s = _SOURCES[task]
    frame = _filter(task, _read(s))[[s.label, *s.features]].dropna()
    if len(frame) > 20_000:
        frame = frame.sample(n=20_000, random_state=_SAMPLE_SEED)
    values = frame.pop(s.label)
    if s.positive == "damage_yes":
        positive = values.isin(["M", "S", "D"])
    elif s.positive == "multilane":
        positive = values.str.startswith("Multilane")
    elif s.positive == ">0":
        positive = values > 0
    elif s.positive == ">=37.5":
        positive = values >= 37.5
    else:
        positive = values == s.positive
    for col in s.features:
        if col in s.categorical:
            frame[col] = frame[col].astype(str).str.strip().astype(object)
        else:
            frame[col] = pd.to_numeric(frame[col]).astype(np.float64)
    return frame, positive.to_numpy(dtype=np.int8)


def _design(frame, y, cat_features, seed):
    ids, _ = pd.factorize(pd.MultiIndex.from_frame(frame))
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
    if x.shape[1] > 150 or not np.isfinite(x).all():
        raise ValueError("Invalid feature matrix")
    keys = _profile_keys(x)
    if np.isin(keys[test], keys[train]).any():
        raise ValueError("Overlapping train and test profiles")
    return Design(x[train], y[train], x[test], y[test], groups,
                  frame.iloc[train].reset_index(drop=True), frame.iloc[test].reset_index(drop=True),
                  cat_features, frame.index.to_numpy()[train], frame.index.to_numpy()[test])


def load_design(task: str, seed: int) -> Design:
    frame, y = _prepare(task)
    s = _SOURCES[task]
    if len(frame) != s.rows:
        raise ValueError(f"{task}: unexpected sample size")
    return _design(frame, y, [s.features.index(k) for k in s.categorical], seed)


def load_split(task: str, seed: int):
    d = load_design(task, seed)
    return d.x, d.y, d.test, d.yt


def load_groups(task: str, seed: int) -> np.ndarray:
    return load_design(task, seed).groups


def load_native(task: str, seed: int):
    d = load_design(task, seed)
    return d.native_train, d.y, d.native_test, d.yt, d.cat_features
