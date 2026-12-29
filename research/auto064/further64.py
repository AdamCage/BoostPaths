"""Second open panel for 064. The module never fits or evaluates a model."""

import argparse
import csv
import io
import json
import sys
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = ROOT / "outputs" / "auto064" / "further"
REVISION = "1dcc2bf5f955cc1224a3e1307256e1fe86b68dae"
SITE = f"https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/{REVISION}/csv"
sys.path[:0] = [str(HERE), str(ROOT / "src")]
from public64 import EXPECTED as PREVIOUS
from public_sources import SOURCES as PREVIOUS_FILES

from boostpaths.development_registry import blocked_families, read


@dataclass(frozen=True)
class Spec:
    name: str
    sources: str
    target: str
    labels: tuple
    numeric: str
    factors: dict
    unit: str = ""


YN = ("no", "yes")
BIT = ("0", "1")


def binary(names, levels=BIT):
    return dict.fromkeys(names.split(), levels)


SPECS = (
    Spec(
        "cars04",
        "openintro/cars04",
        "suv",
        ("FALSE", "TRUE"),
        "eng_size ncyl horsepwr city_mpg hwy_mpg weight wheel_base length width",
        {},
        "name",
    ),
    Spec(
        "lego",
        "openintro/lego_population",
        "size",
        ("Small", "Large"),
        "pieces unique_pieces minifigures pages",
        {},
        "item_number",
    ),
    Spec(
        "hawks",
        "Stat2Data/Hawks",
        "Age",
        ("I", "A"),
        "Wing Weight Culmen Hallux Tail",
        {"Species": ("CH", "RT", "SS")},
        "BandNumber",
    ),
    Spec(
        "ames",
        "openintro/ames",
        "Central.Air",
        ("N", "Y"),
        "area Lot.Area Year.Built Year.Remod.Add Total.Bsmt.SF X1st.Flr.SF X2nd.Flr.SF "
        "Full.Bath Half.Bath Bedroom.AbvGr TotRms.AbvGrd Garage.Cars Garage.Area Fireplaces",
        {},
        "PID",
    ),
    Spec(
        "windsor",
        "AER/HousePrices",
        "fullbase",
        YN,
        "lotsize bedrooms bathrooms stories garage",
        binary("driveway gasheat aircon prefer", YN),
    ),
    Spec(
        "computers",
        "Ecdat/Computers",
        "cd",
        YN,
        "speed hd ram screen",
        binary("premium", YN),
    ),
    Spec(
        "pima",
        "MASS/Pima.tr MASS/Pima.te",
        "type",
        ("No", "Yes"),
        "npreg bp skin bmi age",
        {},
    ),
    Spec(
        "injury",
        "wooldridge/injury",
        "hosp",
        BIT,
        "age prewage",
        {
            **binary("male married ky head neck upextr trunk lowback lowextr occdis"),
            "indust": ("1", "2", "3"),
        },
    ),
    Spec(
        "creditcard",
        "AER/CreditCard",
        "card",
        YN,
        "reports age income dependents months",
        binary("owner selfemp", YN),
    ),
    Spec(
        "autobi",
        "insuranceData/AutoBi",
        "ATTORNEY",
        ("2", "1"),
        "CLMAGE",
        {**binary("CLMSEX CLMINSUR SEATBELT", ("1", "2")), "MARITAL": tuple("1234")},
        "CASENUM",
    ),
    Spec(
        "jtrain2",
        "wooldridge/jtrain2",
        "unem78",
        BIT,
        "age educ re74 re75",
        binary("train black hisp married nodegree"),
    ),
    Spec(
        "jobs",
        "mediation/jobs",
        "work1",
        ("psyump", "psyemp"),
        "econ_hard depress1 age",
        {
            **binary("treat sex"),
            "occp": (
                "clerical/kindred",
                "craftsmen/foremen/kindred",
                "laborers/service wrks",
                "manegerial",
                "operatives/kindred wrks",
                "professionals",
                "sales workers",
            ),
            "marital": ("divrcd", "married", "nevmarr", "separtd", "widowed"),
            "nonwhite": ("white0", "non.white1"),
            "educ": ("bach", "gradwk", "highsc", "lt-hs", "somcol"),
            "income": ("15t24k", "25t39k", "40t49k", "50k+", "lt15k"),
        },
    ),
    Spec(
        "charity",
        "wooldridge/charity",
        "respond",
        BIT,
        "weekslast giftlast avggift",
        binary("resplast"),
    ),
)


def _read_manifest(name, column):
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = {row[column]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"{name}: duplicate key")
    return result


def _download(pointer, source):
    path = CACHE / (pointer.split("/")[-1] + ".csv")
    if source["url"] != f"{SITE}/{pointer}.csv":
        raise ValueError("Unexpected source URL")
    exists = path.exists()
    if exists:
        raw = path.read_bytes()
    else:
        with urlopen(source["url"], timeout=60) as response:
            raw = response.read()
    if sha256(raw).hexdigest() != source["sha256"]:
        raise ValueError(f"{pointer}: raw checksum mismatch")
    if not exists:
        CACHE.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=CACHE, delete=False) as tmp:
            tmp.write(raw)
        Path(tmp.name).replace(path)
    df = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)
    if df.shape != (int(source["rows"]), int(source["cols"]) + 1):
        raise ValueError(f"{pointer}: unexpected shape")
    return df


def _read(spec, manifest):
    frames = [_download(p, manifest[p]) for p in spec.sources.split()]
    if any(not f.columns.equals(frames[0].columns) for f in frames[1:]):
        raise ValueError(f"{spec.name}: partition schema mismatch")
    df = pd.concat(frames, ignore_index=True)
    fields = [*spec.numeric.split(), *spec.factors, spec.target]
    if len(fields) != len(set(fields)) or {"rownames", spec.unit}.intersection(fields):
        raise ValueError(f"{spec.name}: unexpected fields")
    if spec.unit:
        identities = df[spec.unit].str.strip().str.casefold()
        df = df[~identities.isin(["", "na", "?"]) & ~identities.duplicated(keep=False)]
    if spec.name == "creditcard":
        df = df[pd.to_numeric(df.age, errors="coerce").between(18, 100)]
    eligible = len(df)
    d = df[fields].replace(["", "NA", "?", "NaN"], np.nan).dropna()
    if spec.name == "cars04":
        d = d[d.ncyl.astype(float) > 0]
    return d, eligible


def _encode(d, spec):
    x = [d[spec.numeric.split()].to_numpy(dtype=float)]
    for field, levels in spec.factors.items():
        if not d[field].isin(levels).all():
            raise ValueError(f"{spec.name}: unexpected category for {field}")
        values = d[field].to_numpy()[:, None] == np.array(levels)
        x.append(values[:, 1:] if len(levels) == 2 else values)
    x = np.ascontiguousarray(np.column_stack(x), dtype=np.float64)
    if not np.isfinite(x).all() or set(d[spec.target]) != set(spec.labels):
        raise ValueError(f"{spec.name}: invalid predictors or target")
    y = (d[spec.target].to_numpy() == spec.labels[1]).astype(np.int64)
    return x, y


def _reduce(x, i):
    order = np.random.default_rng([640514, i, 0]).permutation(len(x))
    _, first, groups, sizes = np.unique(
        x[order], axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    keep = np.sort(order[first])
    if len(keep) > 3000:
        rng = np.random.default_rng([640514, i, 1])
        keep = np.sort(rng.choice(keep, size=3000, replace=False))
    membership = np.empty(len(x), dtype=np.int64)
    membership[order] = groups.ravel()
    return keep, membership, sizes


def _prepare(i, spec, manifest):
    d, eligible = _read(spec, manifest)
    x, y = _encode(d, spec)
    separate = any(
        (x[y == j].max(axis=0) < x[y != j].min(axis=0)).any() for j in (0, 1)
    )
    keep, groups, sizes = _reduce(x, i)
    counts = np.bincount(groups, weights=y)
    conflicts = ((counts > 0) & (counts < sizes)).sum()
    x, y = x[keep], y[keep]
    reasons = [
        key
        for key, excluded in (
            ("separation", separate),
            ("size", len(y) < 328),
            ("compression", 5 * len(sizes) < len(d)),
            ("columns", not 2 <= x.shape[1] <= 64),
            ("minority", np.bincount(y, minlength=2).min() < 10),
        )
        if excluded
    ]
    report = {
        "name": spec.name,
        "eligible": eligible,
        "complete": len(d),
        "unique": len(sizes),
        "conflicts": int(conflicts),
        "n": len(y),
        "p": x.shape[1],
        "ones": int(y.sum()),
        "sensitive": int(5 * len(sizes) < 4 * len(d)),
        "status": "+".join(reasons) or "include",
        "sha256": sha256(
            x.astype("<f8").tobytes() + y.astype("i1").tobytes()
        ).hexdigest(),
    }
    return (spec.name, x, y), report


def _load(audit=False):
    manifest = _read_manifest("further_sources.csv", "source")
    stats = _read_manifest("further_stats.csv", "name")
    if list(manifest) != [p for spec in SPECS for p in spec.sources.split()]:
        raise ValueError("Source manifest mismatch")
    if list(stats) != [s.name for s in SPECS]:
        raise ValueError("Prepared manifest mismatch")
    registry = read()
    old = json.loads(
        (HERE.parent / "maxbias" / "novel_sources.json").read_text(encoding="utf-8")
    )
    seen = {
        key.casefold()
        for row in old
        for key in (
            row["task"],
            row["title"],
            row["sha256"],
            row["stats"]["prepared_sha256"],
        )
    }
    for src in PREVIOUS_FILES:
        seen.update(
            (src.name, src.pointer.casefold(), src.sha256, PREVIOUS[src.name][-1])
        )
    for i, spec in enumerate(SPECS, 1):
        expected = stats[spec.name]
        if not audit and expected["status"] != "include":
            continue
        triple, result = _prepare(i, spec, manifest)
        if expected != {k: str(v) for k, v in result.items()}:
            raise ValueError(f"{spec.name}: preparation changed")
        aliases = [spec.name, result["sha256"]]
        for pointer in spec.sources.split():
            info = manifest[pointer]
            aliases.extend(
                [pointer, pointer.split("/")[1], info["title"], info["sha256"]]
            )
        names = {v.casefold() for v in aliases}
        if seen.intersection(names) or blocked_families(registry, *aliases):
            raise ValueError(f"{spec.name}: known source overlap")
        seen.update(names)
        yield triple, result


def panels():
    """Ordered (task, C-contiguous float64 matrix, int64 labels) for eligible tasks."""
    return [triple for triple, _ in _load()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit", action="store_true", help="Recheck excluded tables too"
    )
    args = parser.parse_args()
    for (name, _, _), report in _load(args.audit):
        print(name, report["status"], report["n"], report["p"], report["ones"])
