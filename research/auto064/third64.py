"""Reproduce the third open panel using a frozen set of sources and profiles."""

import argparse
import io
import json
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = ROOT / "outputs" / "auto064" / "third"
STREAM = 641104
sys.path[:0] = [str(HERE), str(ROOT / "src")]
from further64 import (
    BIT,
    PREVIOUS,
    PREVIOUS_FILES,
    SITE,
    YN,
    Spec,
    _encode,
    _read_manifest,
    binary,
)

from boostpaths.development_registry import blocked_families, read

NY = ("No", "Yes")
SEX = ("female", "male")
BOOLEAN = ("FALSE", "TRUE")

SPECS = (
    Spec(
        "pines",
        "Stat2Data/Pines",
        "Deer97",
        BIT,
        "Hgt90 Hgt96 Diam96 Grow96 Cover95 Fert Spacing Deer95",
        {},
        "Row Col",
    ),
    Spec(
        "goldenrod",
        "Stat2Data/Goldenrod",
        "Fly04",
        ("n", "y"),
        "Gdiam04 Stdiam04 Wall04",
        {},
    ),
    Spec(
        "gunnels",
        "Stat2Data/Gunnels",
        "Gunnel",
        BIT,
        "Fromlow Slope Rw Amphiso Pool Water",
        {"Subst": tuple(map(str, range(1, 14)))},
    ),
    Spec(
        "hotel",
        "bayesrules/hotel_bookings",
        "is_canceled",
        BIT,
        "lead_time arrival_date_week_number stays_in_weekend_nights stays_in_week_nights "
        "adults children babies previous_cancellations previous_bookings_not_canceled",
        {
            "hotel": ("City Hotel", "Resort Hotel"),
            "meal": ("BB", "FB", "HB", "SC"),
            "market_segment": (
                "Complementary",
                "Corporate",
                "Direct",
                "Groups",
                "Offline TA/TO",
                "Online TA",
            ),
            "distribution_channel": ("Corporate", "Direct", "GDS", "TA/TO"),
            "reserved_room_type": tuple("ABCDEFGH"),
        },
    ),
    Spec(
        "email12",
        "openintro/email",
        "spam",
        BIT,
        "to_multiple from cc image attach dollar inherit viagra password num_char line_breaks "
        "format re_subj exclaim_subj urgent_subj exclaim_mess",
        {"winner": YN, "number": ("none", "small", "big")},
    ),
    Spec(
        "spotify",
        "bayesrules/spotify",
        "mode",
        BIT,
        "danceability energy loudness speechiness acousticness instrumentalness liveness "
        "valence tempo duration_ms",
        {},
        "track_id",
    ),
    Spec(
        "bechdel",
        "fivethirtyeight/bechdel",
        "binary",
        ("FAIL", "PASS"),
        "year budget_2013",
        {},
        "imdb",
    ),
    Spec(
        "saratoga",
        "mosaicData/SaratogaHouses",
        "newConstruction",
        NY,
        "lotSize livingArea bedrooms fireplaces bathrooms rooms",
        {
            "heating": ("electric", "hot air", "hot water/steam"),
            "fuel": ("electric", "gas", "oil"),
            "sewer": ("none", "public/commercial", "septic"),
            **binary("waterfront centralAir", NY),
        },
    ),
    Spec(
        "caschools",
        "AER/CASchools",
        "grades",
        ("KK-06", "KK-08"),
        "students teachers calworks lunch computer expenditure income english",
        {},
        "district",
    ),
    Spec(
        "placement",
        "Stat2Data/MathPlacement",
        "CourseSuccess",
        BIT,
        "Gender Rank Size GPAadj PlcmtScore",
        {},
        "Student",
    ),
    Spec(
        "catholic",
        "wooldridge/catholic",
        "hsgrad",
        BIT,
        "female motheduc fatheduc lfaminc cathhs",
        {},
        "id",
    ),
    Spec(
        "distance",
        "AER/CollegeDistance",
        "home",
        YN,
        "score unemp wage distance tuition",
        {
            "gender": SEX,
            **binary("fcollege mcollege urban", YN),
            "income": ("low", "high"),
            "region": ("other", "west"),
        },
    ),
    Spec(
        "econmath",
        "wooldridge/econmath",
        "calculus",
        BIT,
        "age male econhs hsgpa acteng actmth fathcoll mothcoll",
        {},
    ),
    Spec(
        "cowles",
        "carData/Cowles",
        "volunteer",
        YN,
        "neuroticism extraversion",
        {"sex": SEX},
    ),
    Spec(
        "botswana",
        "wooldridge/fertil2",
        "tv",
        BIT,
        "age educ urban electric radio bicycle",
        {},
    ),
    Spec(
        "flying",
        "fivethirtyeight/flying",
        "recline_eliminate",
        BOOLEAN,
        "",
        {
            "gender": ("Female", "Male"),
            "age": ("18-29", "30-44", "45-60", "> 60"),
            "children_under_18": BOOLEAN,
            "household_income": (
                "$0 - $24,999",
                "$25,000 - $49,999",
                "$50,000 - $99,999",
                "$100,000 - $149,999",
            ),
            "education": (
                "Bachelor degree",
                "Graduate degree",
                "High school degree",
                "Less than high school degree",
                "Some college or Associate degree",
            ),
            "location": (
                "East North Central",
                "East South Central",
                "Middle Atlantic",
                "Mountain",
                "New England",
                "Pacific",
                "South Atlantic",
                "West North Central",
                "West South Central",
            ),
            "frequency": (
                "A few times per month",
                "A few times per week",
                "Every day",
                "Never",
                "Once a month or less",
                "Once a year or less",
            ),
        },
        "respondent_id",
    ),
    Spec(
        "pulse",
        "bayesrules/pulse_of_the_nation",
        "ghosts",
        NY,
        "income age books transformers",
        {
            "education": (
                "College degree",
                "Graduate degree",
                "High school",
                "Other",
                "Some college",
            )
        },
    ),
)


def _raw(spec, record):
    pointer = spec.sources
    path = CACHE / (pointer.split("/")[-1] + ".csv")
    if record["url"] != f"{SITE}/{pointer}.csv":
        raise ValueError(f"{pointer}: URL changed")
    exists = path.exists()
    if exists:
        raw = path.read_bytes()
    else:
        with urlopen(record["url"], timeout=60) as response:
            raw = response.read()
    if sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError(f"{pointer}: raw checksum mismatch")
    if not exists:
        CACHE.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=CACHE, delete=False) as tmp:
            tmp.write(raw)
        Path(tmp.name).replace(path)
    df = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)
    if (
        df.shape != (int(record["rows"]), int(record["cols"]) + 1)
        or not df.rownames.is_unique
    ):
        raise ValueError(f"{pointer}: unexpected shape or row IDs")
    return df


def _profiles(df, spec):
    keys = spec.unit.split()
    fields = [*spec.numeric.split(), *spec.factors, spec.target]
    if len(set(fields)) != len(fields) or {"rownames", *keys}.intersection(fields):
        raise ValueError(f"{spec.name}: unexpected fields")
    if keys:
        ids = df[keys].apply(lambda s: s.str.strip().str.casefold())
        df = df.loc[
            ~ids.isin(["", "na", "?"]).any(axis=1) & ~ids.duplicated(keep=False)
        ]
    if spec.name == "goldenrod":
        df = df.loc[df.Fate04.isin(["b", "e", "f", "g", "o"])]
    if spec.name == "hotel":
        df = df.loc[df.meal != "Undefined"]
    if spec.name == "placement":
        df = df.loc[df.Grade.str.fullmatch(r"[A-DF][+-]?")]
        if (
            df.CourseSuccess.eq("1") != df.Grade.isin(["A+", "A", "A-", "B+", "B"])
        ).any():
            raise ValueError("Unexpected grade coding")
    complete = df[fields].replace(["", "NA", "?", "NaN"], np.nan).dropna()
    return _encode(complete, spec), len(df)


def _prepare(i, spec, record):
    (x, y), eligible = _profiles(_raw(spec, record), spec)
    separate = any(
        (x[y == k].max(axis=0) < x[y != k].min(axis=0)).any() for k in (0, 1)
    )
    order = np.random.default_rng([STREAM, i, 0]).permutation(len(y))
    _, first, group, size = np.unique(
        x[order], axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    ones = np.bincount(group.ravel(), weights=y[order])
    conflicts = int(((ones > 0) & (ones < size)).sum())
    keep = np.sort(order[first])
    if len(keep) > 3000:
        rng = np.random.default_rng([STREAM, i, 1])
        keep = np.sort(rng.choice(keep, size=3000, replace=False))
    complete = len(y)
    x, y = x[keep], y[keep]
    reasons = [
        key
        for key, bad in (
            ("ambiguous", spec.name == "goldenrod"),
            ("separation", separate),
            ("size", len(y) < 328),
            ("compression", 5 * len(size) < complete),
            ("columns", not 2 <= x.shape[1] <= 64),
            ("minority", np.bincount(y, minlength=2).min() < 10),
        )
        if bad
    ]
    report = {
        "name": spec.name,
        "eligible": eligible,
        "complete": complete,
        "unique": len(size),
        "conflicts": conflicts,
        "n": len(y),
        "p": x.shape[1],
        "ones": int(y.sum()),
        "sensitive": int(5 * len(size) < 4 * complete),
        "status": "+".join(reasons) or "include",
        "sha256": sha256(
            x.astype("<f8").tobytes() + y.astype("i1").tobytes()
        ).hexdigest(),
    }
    return (spec.name, x, y), report


def _seen():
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
            (
                src.name,
                src.pointer.casefold(),
                src.pointer.split("/")[-1].casefold(),
                src.sha256,
                PREVIOUS[src.name][-1],
            )
        )
    for row in _read_manifest("further_sources.csv", "source").values():
        seen.update(
            (
                row["source"].casefold(),
                row["source"].split("/")[-1].casefold(),
                row["title"].casefold(),
                row["sha256"],
            )
        )
    for row in _read_manifest("further_stats.csv", "name").values():
        seen.update((row["name"], row["sha256"]))
    return seen


def _load(audit=False):
    manifest = _read_manifest("third_sources.csv", "source")
    stats = _read_manifest("third_stats.csv", "name")
    if list(manifest) != [s.sources for s in SPECS] or list(stats) != [
        s.name for s in SPECS
    ]:
        raise ValueError("Manifest ordering mismatch")
    seen, registry = _seen(), read()
    for i, spec in enumerate(SPECS, 1):
        expected = stats[spec.name]
        if not audit and expected["status"] != "include":
            continue
        meta = manifest[spec.sources]
        triple, result = _prepare(i, spec, meta)
        if expected != {k: str(v) for k, v in result.items()}:
            raise ValueError(f"{spec.name}: preparation changed")
        aliases = [
            spec.name,
            spec.sources,
            spec.sources.split("/")[-1],
            meta["title"],
            meta["sha256"],
            result["sha256"],
        ]
        names = {v.casefold() for v in aliases}
        if seen.intersection(names) or blocked_families(registry, *aliases):
            raise ValueError(f"{spec.name}: known source overlap")
        seen.update(names)
        yield triple, result


def panels():
    """Return all accepted (name, X, y) in fixed order with float64 X and int64 y."""
    return [triple for triple, _ in _load()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit", action="store_true", help="Recheck excluded tables too"
    )
    for (name, _, _), report in _load(parser.parse_args().audit):
        print(name, report["status"], report["n"], report["p"], report["ones"])
