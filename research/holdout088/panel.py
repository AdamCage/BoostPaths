"""Frozen panel for 088. Pure data preparation, no fit or score imports."""

from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
import re
import tempfile
from urllib.request import urlopen
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

from research.hybrid071.data import _partition, _profile_keys


_CACHE = Path(__file__).resolve().parents[2] / "outputs/holdout088"
_RDATA = ("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/"
          "1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv")
_SAMPLE_SEED = 88000


@dataclass(frozen=True)
class Source:
    file: str
    url: str
    sha256: str
    label: str
    positive: int | bool | str
    features: tuple[str, ...]


_SOURCES = {
    "vehicleloan": Source(
        "46430.arff",
        "https://openml.org/data/v1/download/22121040/LT-Vehicle-Loan-Default-Prediction.arff",
        "9e195cc96c9dc397effbaa3a292224c73cc13dfff7233c7d534a9221c1161fc3",
        "loan_default", 1,
        (
            "disbursed_amount", "asset_cost", "ltv", "employment.type", "perform_cns.score",
            "pri.no.of.accts", "pri.active.accts", "pri.overdue.accts", "pri.current.balance",
            "pri.sanctioned.amount", "pri.disbursed.amount", "sec.no.of.accts",
            "sec.active.accts", "sec.overdue.accts", "sec.current.balance",
            "sec.sanctioned.amount", "sec.disbursed.amount", "primary.instal.amt",
            "sec.instal.amt", "new.accts.in.last.six.months",
            "delinquent.accts.in.last.six.months", "no.of_inquiries",
        ),
    ),
    "padskin": Source(
        "46630.arff",
        "https://openml.org/data/v1/download/22121323/Skin_Cancer_PAD-UFES-20.arff",
        "279fa7a7a7563cbe0a1b6e7ebc9309ffabd8ed5d98e0f23de264900c98d56ecc",
        "biopsed", True,
        (
            "age", "gender", "fitspatrick", "region", "diameter_1", "diameter_2", "itch",
            "grew", "hurt", "changed", "bleed", "elevation",
        ),
    ),
    "techsurvey": Source(
        "46719.arff",
        "https://openml.org/data/v1/download/22121419/mental-health-in-tech-survey.arff",
        "2c2617705f4914d2805dba34a592ab0a02fdce3e060bcdca254786db7361fe23",
        "tech_company", "Yes",
        (
            "Age", "Country", "no_employees", "self_employed", "remote_work", "benefits",
            "care_options", "wellness_program", "seek_help", "anonymity", "leave",
        ),
    ),
    "kickfund": Source(
        "46810.arff",
        "https://openml.org/data/v1/download/22124373/kick_starter_funding.arff",
        "6807ec39c004c49ce7b2d6b32f9abcf0b1d9f65bd44bea31697e0a3b6d18dd13",
        "final_status", "1",
        (
            "goal", "country", "currency", "year_created", "month_created", "days_to_deadline",
        ),
    ),
    "airservice": Source(
        "46920.arff",
        "https://openml.org/data/v1/download/22125231/customer_satisfaction_in_airline.arff",
        "89caa5fa6151c3f715b6783fc759a9222940c91af1899f8be97045e6d9c54707",
        "satisfaction", "satisfied",
        (
            "CustomerType", "Age", "TypeofTravel", "Class", "FlightDistance", "Seatcomfort",
            "DepartureArrivaltimeconvenient", "Foodanddrink", "Gatelocation",
            "Inflightwifiservice", "Inflightentertainment", "Onlinesupport",
            "EaseofOnlinebooking", "Onboardservice", "Legroomservice", "Baggagehandling",
            "Checkinservice", "Cleanliness", "Onlineboarding", "DepartureDelayinMinutes",
            "ArrivalDelayinMinutes",
        ),
    ),
    "jobchange": Source(
        "46935.arff",
        "https://openml.org/data/v1/download/22125246/HR_Analytics_Job_Change_of_Data_Scientists.arff",
        "3103d37cf2da26fca6ea890a52d18db30c56e1d0f8da76438489218fbb57fd63",
        "LookingForJobChange", "Yes",
        (
            "city_development_index", "relevent_experience", "enrolled_university",
            "education_level", "major_discipline", "experience", "last_new_job",
            "training_hours",
        ),
    ),
    "retailrisk": Source(
        "46938.arff",
        "https://openml.org/data/v1/download/22125249/Is-this-a-good-customer.arff",
        "07410aa7b4cd51d48f1b675e43ec8db330156c7e3857ba33afc4c72723401de0",
        "bad_client_target", "Yes",
        (
            "month", "credit_amount", "credit_term", "age", "education", "product_type",
            "having_children_flg", "region", "income", "family_status", "is_client",
        ),
    ),
    "campaign": Source(
        "46940.arff",
        "https://openml.org/data/v1/download/22125251/Marketing_Campaign.arff",
        "9efadbe4dacefaca7064052d95b0306b0614a6dfe71a951cabbd6fbe576f397d",
        "Response", "Yes",
        (
            "Year_Birth", "Education", "Marital_Status", "Income", "Kidhome", "Teenhome",
            "AcceptedCmp1", "AcceptedCmp2", "AcceptedCmp3", "AcceptedCmp4", "AcceptedCmp5",
        ),
    ),
    "pumpkin": Source(
        "46951.arff",
        "https://openml.org/data/v1/download/22125262/Pumpkin_Seeds.arff",
        "9a5eb9515b40239f36b62ed34434172cc1a278f8ace7d23858707e9e965fb6a1",
        "SeedType", "CERCEVELIK",
        (
            "Area", "Perimeter", "Major_Axis_Length", "Minor_Axis_Length", "Convex_Area",
            "Equiv_Diameter", "Eccentricity", "Solidity", "Extent", "Roundness",
            "Aspect_Ration", "Compactness",
        ),
    ),
    "meso351": Source(
        "u351.zip",
        "https://archive.ics.uci.edu/static/public/351/mesothelioma+s+disease+data+set.zip",
        "e3056f0575d3e37910cc9fe191c723c7e5541456a322c7ff6d32ccbee0847541",
        "class of diagnosis", 2,
        (
            "age", "gender", "asbestos exposure", "duration of asbestos exposure",
            "duration of symptoms", "dyspnoea", "ache on chest", "weakness",
            "habit of cigarette", "performance status", "cell count (WBC)",
            "platelet count (PLT)", "sedimentation", "blood lactic dehydrogenise (LDH)",
            "alkaline phosphatise (ALP)", "total protein", "albumin", "glucose",
        ),
    ),
    "sani": Source(
        "u412.zip",
        "https://archive.ics.uci.edu/static/public/412/z+alizadeh+sani.zip",
        "48210a6623fa6112423d9bc357f72fe3fca12ae77866e63e08632e15d95b724e",
        "Cath", "Cad",
        (
            "Age", "Weight", "Length", "Sex", "DM", "HTN", "Current Smoker", "EX-Smoker", "FH",
            "CRF", "CVA", "Airway disease", "Thyroid Disease", "CHF", "DLP", "BP", "PR",
            "Edema", "Weak Peripheral Pulse", "Lung rales", "Systolic Murmur",
            "Diastolic Murmur", "Typical Chest Pain", "Dyspnea", "Function Class", "Atypical",
            "Nonanginal", "LowTH Ang", "Q Wave", "St Elevation",
            "St Depression", "Tinversion", "LVH", "Poor R Progression", "BBB",
        ),
    ),
    "infarction": Source(
        "u579.csv",
        "https://archive.ics.uci.edu/static/public/579/data.csv",
        "335805edbe66e47f0dc322c0d9c010da64384830ad68d80030b705f964ce95ac",
        "OTEK_LANC", 1,
        (
            "AGE", "SEX", "INF_ANAM", "STENOK_AN", "FK_STENOK", "IBS_POST", "GB", "SIM_GIPERT",
            "ZSN_A", "nr_11", "nr_01", "nr_02", "nr_03", "nr_04", "nr_07", "nr_08", "np_01",
            "np_04", "np_05", "np_07", "np_08", "np_09", "np_10", "endocr_01",
        ),
    ),
    "gallstone": Source(
        "u1150.zip",
        "https://archive.ics.uci.edu/static/public/1150/gallstone-1.zip",
        "5c5d93bdeb41b96e4fddb8d302645b491a6776141f0331d5f6adc7c2819b0858",
        "Gallstone Status", 0,
        (
            "Age", "Gender", "Coronary Artery Disease (CAD)", "Hypothyroidism",
            "Hyperlipidemia", "Diabetes Mellitus (DM)", "Height", "Weight",
            "Total Body Water (TBW)", "Extracellular Water (ECW)", "Intracellular Water (ICW)",
            "Extracellular Fluid/Total Body Water (ECF/TBW)", "Total Body Fat Ratio (TBFR) (%)",
            "Lean Mass (LM) (%)", "Body Protein Content (Protein) (%)",
            "Visceral Fat Rating (VFR)", "Bone Mass (BM)", "Muscle Mass (MM)", "Obesity (%)",
            "Total Fat Content (TFC)", "Visceral Fat Area (VFA)",
            "Visceral Muscle Area (VMA) (Kg)", "Glucose", "Total Cholesterol (TC)",
            "Low Density Lipoprotein (LDL)", "High Density Lipoprotein (HDL)", "Triglyceride",
            "Aspartat Aminotransferaz (AST)", "Alanin Aminotransferaz (ALT)",
            "Alkaline Phosphatase (ALP)", "Creatinine", "Glomerular Filtration Rate (GFR)",
            "C-Reactive Protein (CRP)", "Hemoglobin (HGB)", "Vitamin D",
        ),
    ),
    "brant": Source(
        "Stat2Data_FlightResponse.csv",
        _RDATA + "/Stat2Data/FlightResponse.csv",
        "c896a1b207e99070bcef6944fdf51f4a8f43b2318b08e5afed00e8bbd509b0c2",
        "Flight", 1,
        (
            "Altitude", "Lateral",
        ),
    ),
    "union93": Source(
        "wooldridge_fringe.csv",
        _RDATA + "/wooldridge/fringe.csv",
        "b6296d4c803efbbf7f9c155620542d4034c429d2defd66f91086d86932f7ca61",
        "union", 1,
        (
            "exper", "age", "depends", "married", "tenure", "educ", "nrtheast", "nrthcen",
            "south", "male", "office", "ind1", "ind2", "ind3", "ind4", "ind5", "ind6", "ind7",
            "ind8", "ind9",
        ),
    ),
    "allstar": Source(
        "wooldridge_nbasal.csv",
        _RDATA + "/wooldridge/nbasal.csv",
        "15dffe28f32543a5988f7a5fad7152df7f0cf9325e27dac0f429e3328d17f9c1",
        "allstar", 1,
        (
            "exper", "age", "coll", "games", "minutes", "guard", "forward", "points",
            "rebounds", "assists",
        ),
    ),
    "favorite": Source(
        "wooldridge_pntsprd.csv",
        _RDATA + "/wooldridge/pntsprd.csv",
        "3e473868262199f41b01d20d9a70ca55b85b4fccef9edb90924d6e691f9482d5",
        "favwin", 1,
        (
            "spread", "favhome", "neutral", "fav25", "und25",
        ),
    ),
    "births14": Source(
        "openintro_births14.csv",
        _RDATA + "/openintro/births14.csv",
        "0b4ded0985bd058badcc5c0c3afe15f47d42aff5303135f9988b18c409608636",
        "lowbirthweight", "low",
        (
            "fage", "mage", "visits", "gained", "sex", "habit", "marital",
        ),
    ),
    "lendingclub": Source(
        "modeldata_lending_club.csv",
        _RDATA + "/modeldata/lending_club.csv",
        "0e27aa7be8f496fde17083a7ca28487de84ee0e66da6fe09c0d69f19d5adcb7f",
        "Class", "bad",
        (
            "funded_amnt", "term", "annual_inc", "emp_length", "delinq_2yrs", "inq_last_6mths",
            "revol_util", "acc_now_delinq", "open_il_6m", "open_il_12m", "open_il_24m",
            "total_bal_il", "all_util", "inq_fi", "inq_last_12m", "delinq_amnt", "num_il_tl",
            "total_il_high_credit_limit",
        ),
    ),
    "cellquality": Source(
        "modeldata_cells.csv",
        _RDATA + "/modeldata/cells.csv",
        "69d9aed0bd25f8614d622287ea49d3f18fc898e838b3bcefdf9dca52deb1e249",
        "class", "WS",
        (
            "angle_ch_1", "area_ch_1", "avg_inten_ch_1", "avg_inten_ch_2", "avg_inten_ch_3",
            "avg_inten_ch_4", "convex_hull_area_ratio_ch_1", "convex_hull_perim_ratio_ch_1",
            "diff_inten_density_ch_1", "diff_inten_density_ch_3", "diff_inten_density_ch_4",
            "entropy_inten_ch_1", "entropy_inten_ch_3", "entropy_inten_ch_4",
            "eq_circ_diam_ch_1", "eq_ellipse_lwr_ch_1", "eq_ellipse_oblate_vol_ch_1",
            "eq_ellipse_prolate_vol_ch_1", "eq_sphere_area_ch_1", "eq_sphere_vol_ch_1",
            "fiber_align_2_ch_3", "fiber_align_2_ch_4", "fiber_length_ch_1", "fiber_width_ch_1",
            "inten_cooc_asm_ch_3", "inten_cooc_asm_ch_4", "inten_cooc_contrast_ch_3",
            "inten_cooc_contrast_ch_4", "inten_cooc_entropy_ch_3", "inten_cooc_entropy_ch_4",
            "inten_cooc_max_ch_3", "inten_cooc_max_ch_4", "kurt_inten_ch_1", "kurt_inten_ch_3",
            "kurt_inten_ch_4", "length_ch_1", "neighbor_avg_dist_ch_1",
            "neighbor_min_dist_ch_1", "neighbor_var_dist_ch_1", "perim_ch_1", "shape_bfr_ch_1",
            "shape_lwr_ch_1", "shape_p_2_a_ch_1", "skew_inten_ch_1", "skew_inten_ch_3",
            "skew_inten_ch_4", "spot_fiber_count_ch_3", "spot_fiber_count_ch_4",
            "total_inten_ch_1", "total_inten_ch_2", "total_inten_ch_3", "total_inten_ch_4",
            "var_inten_ch_1", "var_inten_ch_3", "var_inten_ch_4", "width_ch_1",
        ),
    ),
    "mailreply": Source(
        "causaldata_black_politicians.csv",
        _RDATA + "/causaldata/black_politicians.csv",
        "31866ccb1166048827c72f924ff5da6af01a2828f458f618ee7ce34b6e359d0d",
        "responded", 1,
        (
            "treat_out", "totalpop", "medianhhincom", "statessquireindex", "urbanpercent",
            "leg_senator", "leg_democrat", "south",
        ),
    ),
    "courts": Source(
        "causaldata_ccdrug.csv",
        _RDATA + "/causaldata/ccdrug.csv",
        "639a8e4f106bdfb9a72511bfad748bfb9ad8c271861aa5c383e718b50032e822",
        "custody", 1,
        (
            "first_offense", "age", "offense", "prev_convictions", "drg_class",
            "drg_culpability",
        ),
    ),
    "sgclaims": Source(
        "insuranceData_SingaporeAuto.csv",
        _RDATA + "/insuranceData/SingaporeAuto.csv",
        "6da55d1a87be41b84a1104c43372ed088d185c3bf8683b8d8515a06963aabb26",
        "Clm_Count", ">0",
        (
            "SexInsured", "VehicleType", "NCD", "AgeCat", "VAgeCat",
        ),
    ),
    "motorcycle": Source(
        "insuranceData_dataOhlsson.csv",
        _RDATA + "/insuranceData/dataOhlsson.csv",
        "782c34d4cf4ccc72b2b70a48db0faf0cdcf59a4d459099e11399cbff6edc253d",
        "antskad", ">0",
        (
            "agarald", "kon", "zon", "mcklass", "fordald", "bonuskl",
        ),
    ),
    "oasis": Source(
        "NeuroDataSets_OASIS_cross_tbl_df.csv",
        _RDATA + "/NeuroDataSets/OASIS_cross_tbl_df.csv",
        "e1d6230f9754b9e4d6b46b0ef5d5c66b4f8c0c21cde4f68057f55d53a91dd64c",
        "CDR", ">0",
        (
            "Age", "M/F", "Educ", "eTIV", "nWBV",
        ),
    ),
    "psafollow": Source(
        "medicaldata_blood_storage.csv",
        _RDATA + "/medicaldata/blood_storage.csv",
        "1c8573dfa3f3687023bbb83691a031e593a0103f2969cd309b6555e76dd36f0f",
        "Recurrence", 1,
        (
            "Age", "FamHx", "PVol", "bGS", "PreopPSA", "PreopTherapy",
        ),
    ),
    "chop": Source(
        "medicaldata_covid_testing.csv",
        _RDATA + "/medicaldata/covid_testing.csv",
        "fc7d7c522749144b2c15c126658401cf653e78d55641b9013ec8f12936303752",
        "result", "positive",
        (
            "gender", "age", "demo_group", "drive_thru_ind", "payor_group", "patient_class",
        ),
    ),
    "els2002": Source(
        "mediation_student.csv",
        _RDATA + "/mediation/student.csv",
        "1ac50689df1e97afede22f5d7db1b27e535e53e3c842ec62b5046b9a650e94b2",
        "fight", 1,
        (
            "attachment", "work", "score", "late", "coed", "smorale", "gender", "income",
            "free", "pared", "catholic",
        ),
    ),
    "thornton": Source(
        "causaldata_thornton_hiv.csv",
        _RDATA + "/causaldata/thornton_hiv.csv",
        "02f6ddae15abbd80aa9f56872a922cca4bcbba4ea0af1eac5fcce062df079522",
        "got", 1,
        (
            "distvct", "tinc", "age",
        ),
    ),
    "books": Source(
        "bayesrules_book_banning.csv",
        _RDATA + "/bayesrules/book_banning.csv",
        "059d36d8d686bfe20e4489e07d419f0b8c8e055db431f4168989027068227ea7",
        "removed", 1,
        (
            "year", "explicit", "antifamily", "occult", "language", "lgbtq", "violent",
            "political_value_index", "median_income", "hs_grad_rate", "college_grad_rate",
        ),
    ),
}


def tasks() -> list[str]:
    return list(_SOURCES)


def _bytes(source: Source) -> bytes:
    path = _CACHE / source.file
    download = not path.exists()
    if download:
        with urlopen(source.url, timeout=180) as stream:
            raw = stream.read()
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


def _workbook(source: Source, raw: bytes) -> pd.DataFrame:
    """Read cached scalar values on sheet 1 of three pinned UCI workbooks."""
    with ZipFile(io.BytesIO(raw)) as archive:
        content = archive.read(archive.namelist()[0])
    if source.file == "u1150.zip":
        with ZipFile(io.BytesIO(content)) as nested:
            content = nested.read("dataset-uci.xlsx")
    with ZipFile(io.BytesIO(content)) as book:
        sheet = ElementTree.fromstring(book.read("xl/worksheets/sheet1.xml"))
        ns = sheet.tag.split("}")[0] + "}"  # Both strict and transitional OOXML.
        strings = ElementTree.fromstring(book.read("xl/sharedStrings.xml"))
        shared = ["".join(t.text or "" for t in s.iter(ns + "t")).strip() for s in strings]
        rows = []
        for row in sheet.iter(ns + "row"):
            values = {}
            for cell in row.iter(ns + "c"):
                key = cell.get("r").rstrip("0123456789")
                val = cell.findtext(ns + "v")
                if val is None:
                    continue
                if cell.get("t") == "s":
                    values[key] = shared[int(val)]
                elif cell.get("t") == "str":
                    values[key] = val.strip()
                else:
                    values[key] = float(val)
            if values:
                rows.append(values)
    return pd.DataFrame(rows[1:], columns=list(rows[0])).rename(columns=rows[0])


def _read(source: Source) -> pd.DataFrame:
    raw = _bytes(source)
    if source.file.endswith(".zip"):
        return _workbook(source, raw)
    if source.file.endswith(".arff"):
        # Pinned dense ARFF files have no spaces in attribute names.
        header, data = re.split(r"(?im)^@data\s*\r?\n", raw.decode("utf8"), maxsplit=1)
        fields = re.findall(r"(?im)^@attribute[ \t]+(\S+)", header)
        quote = "'" if source.file in {"46719.arff", "46810.arff"} else '"'
        df = pd.read_csv(io.StringIO(data), header=None, na_values=["?", "UNK"],
                         quotechar=quote, escapechar="\\", skipinitialspace=True, low_memory=False)
        df.columns = [field.strip("'\"") for field in fields]
        for c in df.select_dtypes(include=["string", "object"]):
            if pd.api.types.is_string_dtype(df[c]):
                df[c] = df[c].str.strip("'\" ").replace({"?": np.nan, "": np.nan})
        return df
    encoding = "cp1252" if source.file == "bayesrules_book_banning.csv" else "utf8"
    return pd.read_csv(io.BytesIO(raw), na_values=["?"], encoding=encoding)


def _one_per(df: pd.DataFrame, *cols: str) -> pd.DataFrame:
    """One random representative per key, ignoring values in other fields."""
    keys = list(cols)
    return df.dropna(subset=keys).sample(frac=1, random_state=_SAMPLE_SEED).drop_duplicates(keys)


def _prepare(name: str) -> tuple[pd.DataFrame, np.ndarray]:
    source = _SOURCES[name]
    df = _read(source)
    if name == "padskin":
        df = _one_per(df, "patient_id")
    elif name == "techsurvey":
        df = df[df.Age.between(18, 100)]
    elif name == "kickfund":
        for col in ("name", "desc"):
            key = df[col].str.casefold().str.replace(r"\W+", "", regex=True)
            df = _one_per(df.assign(key=key.replace("", np.nan)), "key")
        created = pd.to_datetime(df.created_at, unit="s", utc=True)
        df = df.assign(year_created=created.dt.year, month_created=created.dt.month,
                       days_to_deadline=(df.deadline - df.created_at) // 86400)
        df = df[df.days_to_deadline >= 0]
    elif name == "campaign":
        df = _one_per(df, "Year_Birth", "Income", "Dt_Customer", "Education")
    elif name == "meso351":
        # This workbook stores some measurements as text, others as numbers.
        df = df.apply(pd.to_numeric)
    elif name == "cellquality":
        df = df[df["case"] == "Train"]
    elif name == "mailreply":
        df = _one_per(df, "totalpop", "medianhhincom")
    elif name == "motorcycle":
        df = df[df.duration > 0]
    elif name == "oasis":
        df = df[df.ID.str.endswith("_MR1")]
    elif name == "chop":
        df = _one_per(df, "subject_id")
        df = df[df.result.isin(["positive", "negative"])]
    elif name == "els2002":
        df = _one_per(df, "SCH_ID")
    elif name == "books":
        author = df.author.str.casefold().str.replace(r"\W+", "", regex=True)
        df = _one_per(_one_per(df.assign(author=author), "book_id"), "author")
    df = df[[source.label, *source.features]].dropna()
    if len(df) > 20_000:
        df = df.sample(n=20_000, random_state=_SAMPLE_SEED)
    values = df.pop(source.label)
    positive = values > 0 if source.positive == ">0" else values == source.positive
    return df, positive.to_numpy(dtype=np.int8)


def load_split(name: str, seed: int):
    """Split by raw profiles, fit one-hot levels only on the outer training set."""
    frame, y = _prepare(name)
    groups, _ = pd.factorize(pd.MultiIndex.from_frame(frame))
    train, test = _partition(groups, seed)
    numeric = frame.select_dtypes(include=np.number)
    categorical = frame.drop(columns=numeric.columns)
    x = numeric.to_numpy(dtype=np.float64)
    if len(categorical.columns):
        encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        encoder.fit(categorical.iloc[train])
        x = np.column_stack((x, encoder.transform(categorical)))
    if x.shape[1] > 150 or not np.isfinite(x).all():
        raise ValueError(f"Bad feature matrix: {name}")
    keys = _profile_keys(x)
    if np.intersect1d(keys[train], keys[test]).size:
        raise ValueError(f"Overlapping profiles: {name}")
    return x[train], y[train], x[test], y[test]
