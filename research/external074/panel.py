"""Frozen Rdatasets sources and feature lists for 074. See sources.md."""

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


_CACHE = Path(__file__).resolve().parents[2] / "outputs/external074"
_REV = "1dcc2bf5f955cc1224a3e1307256e1fe86b68dae"
_BASE = f"https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/{_REV}"


@dataclass(frozen=True)
class Source:
    path: str
    label: str
    positive: str
    features: str
    sha256: str


_SOURCES = {
    "affairs": Source(
        "AER/Affairs", "affairs", ">0",
        "gender age yearsmarried children religiousness education occupation rating",
        "68fbf471924508e2b86c913b7ade8adf291498517bb12bbd8e5318fe04482a0b",
    ),
    "ausvisits": Source(
        "AER/DoctorVisits", "visits", ">0",
        "gender age income illness reduced health private freepoor freerepat nchronic lchronic",
        "156452d7b7e2d5c8758517f33c19dd15443f5ab180bdefabae6da94413bd0bad",
    ),
    "nmes": Source(
        "AER/NMES1988", "hospital", ">0",
        "health chronic adl region age afam gender married school income employed insurance medicaid",
        "cbaf6eb0ae09f36ef6ff64efe6e31c1e2e18e2c0b95d5813a9ebb63ded19fd3f",
    ),
    "medicaid": Source(
        "AER/Medicaid1986", "visits", ">0",
        "children age income access married gender school enroll program",
        "23043d31150ea99d2af10aaddb0fa4b3cf00e9c038872a953ba8a8929750ddd5",
    ),
    "spainfood": Source(
        "Ecdat/BudgetFood", "town", "5",
        "wfood totexp age size",
        "f1a308b45002f856eddffb3f23ac2e255a4542fb1c846a6e48cdb49d61ca0eeb",
    ),
    "ukbudget": Source(
        "Ecdat/BudgetUK", "children", "2",
        "wfood wfuel wcloth walc wtrans totexp income age",
        "9089f1a97894389e0f83060b61b5ec51ae4c60634afdfff5e9514514af4c2da6",
    ),
    "ces11": Source(
        "carData/CES11", "abortion", "Yes",
        "province gender importance education urban",
        "42cab9306f829925f058cb5c19d7605583d47dc59bcc65852bce909c604d8bad",
    ),
    "chile88": Source(
        "carData/Chile", "vote", "Y",
        "region population sex age education income",
        "2f825754d58d18414f97ba8190c37b3bd9d2de1983d04bfa106e03327abd7e70",
    ),
    "chds": Source(
        "openintro/babies", "smoke", "1",
        "bwt gestation parity age height weight",
        "d4dd736e70cd6d1038fbbcce2f32c7fa444713f3d4176ca1ad28e58125bcc795",
    ),
    "bdims": Source(
        "openintro/bdims", "sex", "1",
        "bia_di bii_di bit_di che_de che_di elb_di wri_di kne_di ank_di sho_gi che_gi wai_gi nav_gi hip_gi thi_gi bic_gi for_gi kne_gi cal_gi ank_gi wri_gi age wgt hgt",
        "f8bdfb32096409c61dadcfbf0bc1fef7f57fa990713fb086eb37611fd422d071",
    ),
    "satgpa": Source(
        "openintro/satgpa", "fy_gpa", ">=3",
        "sex sat_v sat_m hs_gpa",
        "785be55b4748beb70412fe60a475415a38e2efea6943afa4d5fffd65d0cbefec",
    ),
    "yrbss": Source(
        "openintro/yrbss", "physically_active_7d", ">=5",
        "age gender grade height weight hours_tv_per_school_day school_night_hours_sleep",
        "35a423b60beda0697f7c9f572676ef00bbdc2647c4a3fe93f39c9fcec5b3a8d2",
    ),
    "lahomes": Source(
        "openintro/LAhomes", "pool", "Y",
        "type bed bath garage sqft city",
        "0d5b3349e1f0851166d5aa50f81ee3855f1a60e6bb526a81ce84c734e1a3a3dc",
    ),
    "sopa": Source(
        "openintro/piracy", "chamber", "senate",
        "party money_pro money_con years",
        "d7202e30c96ab06cf2c88195bb4bedf3040c70e3dd109b467250c80de55dd4bd",
    ),
    "gss10": Source(
        "openintro/gss2010", "grass", "LEGAL",
        "hrsrelax mntlhlth hrs1 degree",
        "7ea68af1a145af5aaa5cfd6a4088f61bec0a6ad600c6bdb70d63a96ad9963ef3",
    ),
    "sapa": Source(
        "psych/bfi", "gender", "2",
        "A1 A2 A3 A4 A5 C1 C2 C3 C4 C5 E1 E2 E3 E4 E5 N1 N2 N3 N4 N5 O1 O2 O3 O4 O5 education age",
        "68ae71a96c2157b0c49b8d8f8ccaee1292f5e92adce9a3f202fdc7efac883dc9",
    ),
    "essgb": Source(
        "stevedata/ESS9GB", "imbgeco", ">=6",
        "agea female eduyrs uempla hinctnta lrscale region",
        "8663d7e33c6e2c3e2a5eef8515f6e08cf1d48a9be4def3537fce2dd65a21f2d8",
    ),
    "anes84": Source(
        "stevedata/anes_vote84", "vote", "1",
        "age educ female south polint govrace",
        "c3506b72d976d2fda13631c78b220d19a2a16bfb546d84969f5446ad10cc23cb",
    ),
    "ecoapple": Source(
        "wooldridge/apple", "ecolbs", ">0",
        "educ regprc ecoprc inseason hhsize male faminc age",
        "79a41f0b14caaa891bc7ce561e59c02c386b2e5ae8d2dcd1bfef47d6f8001e05",
    ),
    "union94": Source(
        "wooldridge/beauty", "union", "1",
        "exper looks goodhlth married south bigcity smllcity service educ female",
        "95fc65c3adbd239f1d95f4f96afbd17f58f4169116c5da13ad9b6e7a0dc18c51",
    ),
    "sleep75": Source(
        "wooldridge/sleep75", "gdhlth", "1",
        "age educ male marr sleep smsa south totwrk yngkid",
        "883b53c589f1cc6971983b7b6defa76dc1df4acec641f3bda7317c09da5c118b",
    ),
    "nass": Source(
        "DAAG/nassCDS", "dead", "dead",
        "dvcat airbag seatbelt frontal sex ageOFocc yearacc yearVeh occRole",
        "33d6f4a2d32e32153817f8df338757c74469b1168b496261313b18422adeadc3",
    ),
    "flchain": Source(
        "survival/flchain", "sex", "M",
        "age sample.yr kappa lambda creatinine mgus",
        "a96bcc58addb4c127e5012c5974aec8c7daf66123ddb104f309a78f158daa563",
    ),
    "charter": Source(
        "camerondata/fishing", "mode", "4",
        "pbeach ppier pprivate pcharter qbeach qpier qprivate qcharter income",
        "f9f97b66c23065ff11597e7c05cd2a65a53638fd8a13225b6efdcf994fd671f7",
    ),
    "rwm84": Source(
        "COUNT/rwm1984", "docvis", ">0",
        "age female married kids hhninc educ self",
        "267fffd26b9f6d91576ea018d076cdcaed4df4a21e551c0b2fc72ad4a7b6abc3",
    ),
}


def tasks() -> list[str]:
    return list(_SOURCES)


def _read(source: Source) -> pd.DataFrame:
    path = _CACHE / (source.path.replace("/", "_") + ".csv")
    download = not path.exists()
    if download:
        with urlopen(f"{_BASE}/csv/{source.path}.csv", timeout=120) as stream:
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
    return pd.read_csv(io.BytesIO(raw))


def _prepare(name: str) -> tuple[pd.DataFrame, np.ndarray]:
    source = _SOURCES[name]
    df = _read(source)
    if name == "chile88":
        df = df[df.vote.isin(["Y", "N"])]
    if name == "nass":
        # One occupant per crash. Within year, caseid = PSU:case:vehicle.
        df = df.assign(crash=df.caseid.str.rsplit(":", n=1).str[0])
        df = df.sample(frac=1, random_state=74000).drop_duplicates(["yearacc", "crash"])
    df = df[[source.label, *source.features.split()]].dropna()
    if len(df) > 15_000:
        df = df.sample(n=15_000, random_state=74000)
    outcome = df.pop(source.label)
    op = source.positive
    if op.startswith(">="):
        positive = outcome >= float(op[2:])
    elif op == ">0":
        positive = outcome > 0
    elif pd.api.types.is_numeric_dtype(outcome):
        positive = outcome == float(op)
    else:
        positive = outcome == op
    return df, positive.to_numpy(dtype=np.int8)


def load_split(name: str, seed: int):
    """Split by exact feature profile. Fit nominal indicators on training rows."""
    frame, y = _prepare(name)
    # Group IDs never enter the model. pd.factorize on rows preserves equality.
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
    if not np.isfinite(x).all() or np.intersect1d(keys[train], keys[test]).size:
        raise ValueError(f"Invalid or overlapping profiles in {name}")
    return x[train], y[train], x[test], y[test]
