"""Explicit public source snapshot for 078. No access to model outputs."""

from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
import re
import tempfile
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

from research.hybrid071.data import _partition, _profile_keys


_CACHE = Path(__file__).resolve().parents[2] / "outputs/validation078"
_RDATA = ("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/"
          "1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv")
_SAMPLE_SEED = 78000


@dataclass(frozen=True)
class Source:
    file: str
    url: str
    sha256: str
    label: str
    positive: int | bool | str
    features: tuple[str, ...]


_SOURCES = {
    "irishcert": Source(
        "451.arff",
        "https://openml.org/data/v1/download/52563/irish.arff",
        "4d79ad272bdbdc5e4cdbcaa30e153aa50439d0e145a86c5ca9900d1224c502d2",
        "Leaving_Certificate", "taken",
        (
            "Sex", "DVRT", "Prestige_score",
        ),
    ),
    "jm1": Source(
        "1053.arff",
        "https://openml.org/data/v1/download/53936/jm1.arff",
        "8f3795e84e8755f1b21b4820c9f3286e60843d3f0a9751c595e0c47e786a7b52",
        "defects", True,
        (
            "loc", "v(g)", "ev(g)", "iv(g)", "n", "v", "l", "d", "i", "e", "b", "t", "lOCode",
            "lOComment", "lOBlank", "locCodeAndComment", "uniq_Op", "uniq_Opnd", "total_Op",
            "total_Opnd", "branchCount",
        ),
    ),
    "phoneme": Source(
        "1489.arff",
        "https://openml.org/data/v1/download/1592281/phoneme.arff",
        "8dcd1c5236cea66cdc4e75cb84fbb4da7a4b1e8b1fe5ad5cd3fd825a1ae4c48b",
        "Class", 2,
        (
            "V1", "V2", "V3", "V4", "V5",
        ),
    ),
    "higgs": Source(
        "23512.arff",
        "https://openml.org/data/v1/download/2063675/higgs.arff",
        "66f2054c7182d72471a5f6e10fd5e3acc0582a5043516905905ff55d2d705151",
        "class", 1,
        (
            "lepton_pT", "lepton_eta", "lepton_phi", "missing_energy_magnitude",
            "missing_energy_phi", "jet1pt", "jet1eta", "jet1phi", "jet1b-tag", "jet2pt",
            "jet2eta", "jet2phi", "jet2b-tag", "jet3pt", "jet3eta", "jet3phi", "jet3b-tag",
            "jet4pt", "jet4eta", "jet4phi", "jet4b-tag", "m_jj", "m_jjj", "m_lv", "m_jlv",
            "m_bb", "m_wbb", "m_wwbb",
        ),
    ),
    "carvana": Source(
        "41162.arff",
        "https://openml.org/data/v1/download/19335679/kick.arff",
        "918b922249d410f9274557850e0f494d51a450a97c4755ce0c6889b82811d0ff",
        "IsBadBuy", 1,
        (
            "Auction", "VehYear", "VehicleAge", "Make", "Color", "Transmission", "VehOdo",
            "Nationality", "Size", "MMRAcquisitionAuctionAveragePrice",
            "MMRAcquisitionAuctionCleanPrice", "MMRAcquisitionRetailAveragePrice",
            "MMRAcquisitonRetailCleanPrice",
        ),
    ),
    "noshow": Source(
        "43439.arff",
        "https://openml.org/data/v1/download/22102264/Medical-Appointment-No-Shows.arff",
        "8f1a0dd72291a26d91cd6cf51d792738e9daa3f39079ac48a7027ef8d1822061",
        "No-show", "Yes",
        (
            "Age", "Gender", "Scholarship", "Hipertension", "Diabetes", "Alcoholism", "Handcap",
            "lead_days", "weekday",
        ),
    ),
    "lawbar": Source(
        "43890.arff",
        "https://openml.org/data/v1/download/22102798/law-school-admission-bianry.arff",
        "7fbec3d2640f76d6544af466b2171567bcae785933546f199e7bbaaae638f765",
        "bar", True,
        (
            "fam_inc", "lsat", "ugpa", "gender", "fulltime",
        ),
    ),
    "heloc": Source(
        "45553.arff",
        "https://openml.org/data/v1/download/22116521/FICO-HELOC-cleaned.arff",
        "a9472491bc142aab47a26aa16d51227aeb942e7ebf3574b08de8ae51accacf39",
        "RiskPerformance", "Bad",
        (
            "ExternalRiskEstimate", "MSinceOldestTradeOpen", "MSinceMostRecentTradeOpen",
            "AverageMInFile", "NumSatisfactoryTrades", "NumTrades60Ever2DerogPubRec",
            "NumTrades90Ever2DerogPubRec", "PercentTradesNeverDelq", "MSinceMostRecentDelq",
            "MaxDelq2PublicRecLast12M", "MaxDelqEver", "NumTotalTrades",
            "NumTradesOpeninLast12M", "PercentInstallTrades", "MSinceMostRecentInqexcl7days",
            "NumInqLast6M", "NumInqLast6Mexcl7days", "NetFractionRevolvingBurden",
            "NetFractionInstallBurden", "NumRevolvingTradesWBalance",
            "NumInstallTradesWBalance", "NumBank2NatlTradesWHighUtilization",
            "PercentTradesWBalance",
        ),
    ),
    "delinq": Source(
        "45577.arff",
        "https://openml.org/data/v1/download/22116561/Give-Me-Some-Credit.arff",
        "1d1a66d10042a3ff8ed4f7712f52c2701ccef1924509cc11420188f512af327a",
        "SeriousDlqin2yrs", 1,
        (
            "RevolvingUtilizationOfUnsecuredLines", "age",
            "NumberOfTime30-59DaysPastDueNotWorse", "DebtRatio", "MonthlyIncome",
            "NumberOfOpenCreditLinesAndLoans", "NumberOfTimes90DaysLate",
            "NumberRealEstateLoansOrLines", "NumberOfTime60-89DaysPastDueNotWorse",
            "NumberOfDependents",
        ),
    ),
    "calhousing": Source(
        "45578.arff",
        "https://openml.org/data/v1/download/22116562/California-Housing-Classification.arff",
        "64b31cdef24d844841b45ab5003df5984784b3811da3ebbc7a8d551890648043",
        "medianHouseValue", True,
        (
            "longitude", "latitude", "housingMedianAge", "totalRooms", "totalBedrooms",
            "population", "households", "medianIncome",
        ),
    ),
    "hmeq": Source(
        "46431.arff",
        "https://openml.org/data/v1/download/22121041/HMEQ_Data.arff",
        "a2a790570efd8891030db4e878ba87a8a0de6b41a6e1fa921afe05a5d6220168",
        "bad", 1,
        (
            "loan", "mortdue", "value", "yoj", "derog", "delinq", "clage", "ninq", "clno",
            "debtinc",
        ),
    ),
    "climate": Source(
        "u252.zip",
        "https://archive.ics.uci.edu/static/public/252/climate+model+simulation+crashes.zip",
        "fe8c0c2b79d1beedf31fbca2db8a97cec3c1b773ee29ed3357a2ff1dc8dd12d0",
        "outcome", 0,
        (
            "vconst_corr", "vconst_2", "vconst_3", "vconst_4", "vconst_5", "vconst_7",
            "ah_corr", "ah_bolus", "slm_corr", "efficiency_factor", "tidal_mix_max",
            "vertical_decay_scale", "convect_corr", "bckgrnd_vdc1", "bckgrnd_vdc_ban",
            "bckgrnd_vdc_eq", "bckgrnd_vdc_psim", "Prandtl",
        ),
    ),
    "skillcraft": Source(
        "u272.zip",
        "https://archive.ics.uci.edu/static/public/272/skillcraft1+master+table+dataset.zip",
        "d6f4f88c2d077a0938cf774ff242df511c9a5801dcc66e4461ffdf893ce23fc2",
        "LeagueIndex", ">=5",
        (
            "APM", "SelectByHotkeys", "AssignToHotkeys", "UniqueHotkeys", "MinimapAttacks",
            "MinimapRightClicks", "NumberOfPACs", "GapBetweenPACs", "ActionLatency",
            "ActionsInPAC", "TotalMapExplored", "WorkersMade", "UniqueUnitsMade",
            "ComplexUnitsMade", "ComplexAbilitiesUsed",
        ),
    ),
    "biopsy": Source(
        "u383.csv",
        "https://archive.ics.uci.edu/static/public/383/data.csv",
        "f71865358287ba3e87192ccc833fb8924efaec7b060f277771305559035ea7d4",
        "Biopsy", 1,
        (
            "Age", "Number of sexual partners", "First sexual intercourse",
            "Num of pregnancies", "Smokes", "Smokes (years)", "Smokes (packs/year)",
            "Hormonal Contraceptives", "Hormonal Contraceptives (years)", "IUD", "IUD (years)",
            "STDs", "STDs (number)",
        ),
    ),
    "support": Source(
        "u880.csv",
        "https://archive.ics.uci.edu/static/public/880/data.csv",
        "9da794bbd5c3a6a816e677cc17535e58c122d9ef4cbefd404489330a9f9cd2de",
        "hospdead", 1,
        (
            "age", "sex", "dzgroup", "num.co", "hday", "diabetes", "dementia", "ca",
        ),
    ),
    "actg175": Source(
        "u890.csv",
        "https://archive.ics.uci.edu/static/public/890/data.csv",
        "cf58638c7687764ccb32d037938142518293d505eec349ccec406d4d42ba9532",
        "cid", 1,
        (
            "trt", "age", "wtkg", "hemo", "drugs", "karnof", "oprior", "z30", "preanti",
            "gender", "symptom", "cd40", "cd80",
        ),
    ),
    "regensburg": Source(
        "u938.csv",
        "https://archive.ics.uci.edu/static/public/938/data.csv",
        "199553cdbc1eec4f6e59ef48d6a911c979a11fe214280d5582ea3f7cb72fce72",
        "Management", "conservative",
        (
            "Age", "Sex", "Height", "Weight", "Migratory_Pain", "Lower_Right_Abd_Pain",
            "Contralateral_Rebound_Tenderness", "Coughing_Pain", "Nausea", "Loss_of_Appetite",
            "Body_Temperature", "WBC_Count",
        ),
    ),
    "shelter": Source(
        "modeldata_cat_adoption.csv",
        _RDATA + "/modeldata/cat_adoption.csv",
        "666b27a79fd7a2cf4f2f8b15836d695df6cd7c92a655ed04c185ea689d26d286",
        "event", 1,
        (
            "sex", "intake_condition", "intake_type", "black", "brown", "brown_tabby", "calico",
            "cream", "gray", "gray_tabby", "orange", "orange_tabby", "tan", "tortie", "white",
        ),
    ),
    "microcomputers": Source(
        "Ecdat_Computers.csv",
        _RDATA + "/Ecdat/Computers.csv",
        "9cfb2d536ea8071941ee43b4765ed857585eefe0db662b1faedf41cd671e7301",
        "premium", "yes",
        (
            "speed", "hd", "ram", "screen", "cd", "multi",
        ),
    ),
    "railchoice": Source(
        "Ecdat_Train.csv",
        _RDATA + "/Ecdat/Train.csv",
        "0e72d7f6473c06933d1223a44249adecd529b6c7e0d17a34eeb5cec1f2ef8d5d",
        "choice", "choice1",
        (
            "price1", "time1", "change1", "comfort1", "price2", "time2", "change2", "comfort2",
        ),
    ),
    "carchoice": Source(
        "Ecdat_Car.csv",
        _RDATA + "/Ecdat/Car.csv",
        "312d2b0126f8904641d26df72ebd8a9f61ec05f91fca129440ae7cded9d33f54",
        "choice", "choice1",
        (
            "college", "hsg2", "coml5", "type1", "type2", "type3", "type4", "type5", "type6",
            "fuel1", "fuel2", "fuel3", "fuel4", "fuel5", "fuel6", "price1", "price2", "price3",
            "price4", "price5", "price6", "range1", "range2", "range3", "range4", "range5",
            "range6", "acc1", "acc2", "acc3", "acc4", "acc5", "acc6", "speed1", "speed2",
            "speed3", "speed4", "speed5", "speed6", "pollution1", "pollution2", "pollution3",
            "pollution4", "pollution5", "pollution6", "size1", "size2", "size3", "size4",
            "size5", "size6", "space1", "space2", "space3", "space4", "space5", "space6",
            "cost1", "cost2", "cost3", "cost4", "cost5", "cost6", "station1", "station2",
            "station3", "station4", "station5", "station6",
        ),
    ),
    "belanche": Source(
        "modeldata_credit_data.csv",
        _RDATA + "/modeldata/credit_data.csv",
        "acd2b41f7923a4b7e2264e6b9ae2eff8f3e8f9ba3080fb6967df1cfec9568cac",
        "Status", "bad",
        (
            "Seniority", "Home", "Time", "Age", "Marital", "Records", "Job", "Expenses",
            "Income", "Assets", "Debt", "Amount", "Price",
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


def _read(source: Source) -> pd.DataFrame:
    raw = _bytes(source)
    if source.file.endswith(".arff"):
        # Restricted to the pinned dense ARFF files. No sparse rows, no blanks in names.
        header, rows = re.split(r"(?im)^@data\s*\r?\n", raw.decode("latin1"), maxsplit=1)
        fields = re.findall(r"(?im)^@attribute[ \t]+(\S+)", header)
        df = pd.read_csv(io.StringIO(rows), header=None, na_values=["?"], comment="%",
                         skipinitialspace=True, low_memory=False)
        df.columns = [field.strip("'\"") for field in fields]
        return df
    compressed = "zip" if source.file.endswith(".zip") else None
    sep = r"\s+" if source.file == "u252.zip" else ","
    return pd.read_csv(io.BytesIO(raw), sep=sep, compression=compressed, na_values=["?"])


def _one_per(df: pd.DataFrame, *cols: str) -> pd.DataFrame:
    # Select representatives before filtering incomplete features, without y.
    return df.dropna(subset=list(cols)).sample(
        frac=1, random_state=_SAMPLE_SEED
    ).drop_duplicates(list(cols))


def _prepare(name: str) -> tuple[pd.DataFrame, np.ndarray]:
    source = _SOURCES[name]
    df = _read(source)
    if name == "noshow":
        df = _one_per(df, "PatientId").copy()
        booked = pd.to_datetime(df.ScheduledDay.str[:10], format="%Y-%m-%d")
        visit = pd.to_datetime(df.AppointmentDay.str[:10], format="%Y-%m-%d")
        df["lead_days"] = (visit - booked).dt.days
        df["weekday"] = visit.dt.day_name()
        df = df[(df.Age >= 0) & (df.lead_days >= 0)]
    elif name == "carvana":
        df = _one_per(df, "Make", "VehYear", "VehOdo").copy()
        df["Transmission"] = df.Transmission.str.upper()
    elif name == "calhousing":
        df = _one_per(df, "longitude", "latitude")
    elif name == "shelter":
        df = _one_per(df, "latitude", "longitude")
    elif name == "railchoice":
        df = _one_per(df, "id")
    elif name == "skillcraft":
        df = _one_per(df, "GameID")
    df = df[[source.label, *source.features]].dropna()
    if len(df) > 30_000:
        df = df.sample(n=30_000, random_state=_SAMPLE_SEED)
    values = df.pop(source.label)
    positive = values >= 5 if source.positive == ">=5" else values == source.positive
    return df, positive.to_numpy(dtype=np.int8)


def load_split(name: str, seed: int):
    """Return X_train, y_train, X_test, y_test for a grouped random split."""
    frame, y = _prepare(name)
    # First occurrence determines group ID. Row labels have no role in partitioning.
    groups, _ = pd.factorize(pd.MultiIndex.from_frame(frame))
    train, test = _partition(groups, seed)
    numeric = frame.select_dtypes(include=np.number)
    categorical = frame.drop(columns=numeric.columns)
    x = numeric.to_numpy(dtype=np.float64)
    if len(categorical.columns):
        encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        encoder.fit(categorical.iloc[train])
        x = np.column_stack((x, encoder.transform(categorical)))
    keys = _profile_keys(x)
    if x.shape[1] > 150 or not np.isfinite(x).all():
        raise ValueError(f"Bad feature matrix: {name}")
    if np.intersect1d(keys[train], keys[test]).size:
        raise ValueError(f"Overlapping profiles: {name}")
    return x[train], y[train], x[test], y[test]
