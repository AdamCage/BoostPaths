"""Reproduce the external 065 panel. Never fit a prediction model."""

import argparse
import csv
import io
import sys
import time
import xml.etree.ElementTree as ET
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = ROOT / "outputs" / "decision065" / "data"
sys.path[:0] = [str(ROOT / "src"), str(HERE.parent / "auto064")]
from third64 import _seen as _earlier

from boostpaths.development_registry import blocked_families, read

STREAM = 650117
MISSING = -1e15
TASKS = (
    "adgeom",
    "madelon",
    "secom",
    "steel",
    "miniboone",
    "climate",
    "wilt",
    "poland",
    "dota",
    "scania",
    "sports",
    "twbank",
    "crowdfund",
    "roads23",
    "airports",
)
SENSORS = {"scania", "secom"}


def _csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _files(row):
    folder = CACHE
    fname = row["filename"]
    if Path(fname).name != fname or not row["url"].startswith("https://"):
        raise ValueError(f"{fname}: invalid manifest")
    path = folder / fname
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(3):
            part = None
            try:
                with (
                    urlopen(row["url"], timeout=180) as src,
                    NamedTemporaryFile(dir=folder, delete=False) as out,
                ):
                    part = Path(out.name)
                    while buf := src.read(1024 * 256):
                        out.write(buf)
                if sha256(part.read_bytes()).hexdigest() != row["sha256"]:
                    raise ValueError(f"{fname}: incomplete transfer or source changed")
                part.replace(path)
                break
            except Exception:
                if part is not None:
                    part.unlink(missing_ok=True)
                if i == 2:
                    raise
                time.sleep(2**i)
    if sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError(f"{fname}: cached SHA-256 mismatch")
    if path.suffix == ".zip":
        with ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise ValueError(f"{fname}: invalid ZIP CRC")
    return path


def _member(i, name):
    with ZipFile(CACHE / f"{i}.zip") as z:
        return io.BytesIO(z.read(name))


def _single(d, groups):
    # Compute key multiplicities before removing any other rows.
    ok = np.ones(len(d), dtype=bool)
    for fields in groups:
        keys = (
            d[fields.split()].astype(str).apply(lambda s: s.str.strip().str.casefold())
        )
        ok &= (
            ~keys.duplicated(keep=False)
            & ~keys.isin(["", "nan", "na", "?", "null"]).any(axis=1)
        ).to_numpy()
    return d.loc[ok].copy()


def _category(values, levels):
    if not values.isin(levels).all():
        raise ValueError(f"{values.name}: unregistered category")
    chosen = levels if len(levels) > 2 else levels[-1:]
    return values.to_numpy()[:, None] == np.asarray(chosen)


def _code(values, levels):
    if not values.isin(levels).all():
        raise ValueError(f"{values.name}: unexpected label")
    return values.eq(levels[1]).to_numpy(dtype=np.int64)


def _adgeom():
    d = pd.read_csv(
        _member(51, "ad.data"), header=None, na_values=["?"], skipinitialspace=True
    )
    groups = np.array(
        [
            v.split("*")[0]
            for v in _member(51, "ad.names").read().decode("latin1").splitlines()
            if "*" in v
        ]
    )
    fields = d.iloc[:, 4:-1].to_numpy(dtype=float)
    if fields.shape[1] != len(groups) or len(set(groups)) != 5:
        raise ValueError("Unexpected token groups")
    x = np.column_stack(
        [d.iloc[:, :4], *[fields[:, groups == v].sum(1) for v in sorted(set(groups))]]
    )
    return x, _code(d.iloc[:, -1], ("nonad.", "ad."))


def _madelon():
    x = np.loadtxt(_member(171, "MADELON/madelon_train.data"))
    y = pd.Series(np.loadtxt(_member(171, "MADELON/madelon_train.labels")))
    return x, _code(y, (-1, 1))


def _secom():
    x = np.loadtxt(_member(179, "secom.data"))
    y = pd.Series(np.loadtxt(_member(179, "secom_labels.data"), usecols=0))
    return x, _code(y, (-1, 1))


def _steel():
    d = np.loadtxt(_member(198, "Faults.NNA"))
    if (
        d.shape[1] != 34
        or not np.isin(d[:, 27:], [0, 1]).all()
        or not (d[:, 27:].sum(1) == 1).all()
    ):
        raise ValueError("Unexpected fault indicators")
    return d[:, 4:27], d[:, -1]


def _miniboone():
    data = _member(199, "MiniBooNE_PID.txt")
    n1, n0 = map(int, data.readline().split())
    x = np.loadtxt(data)
    if x.shape != (n1 + n0, 50):
        raise ValueError("Event dimensions do not match header")
    x[x == -999] = np.nan
    return x, np.arange(len(x)) < n1


def _climate():
    df = pd.read_csv(_member(252, "pop_failures.dat"), sep=r"\s+")
    d = _single(df, ["Study Run"])
    return d.iloc[:, 2:20], _code(d["outcome"], (1, 0))


def _wilt():
    d = pd.read_csv(_member(285, "testing.csv"))
    return d.iloc[:, 1:], _code(d["class"], ("n", "w"))


def _poland():
    content = _member(365, "1year.arff").read().decode("latin1").splitlines()
    start = next(i for i, row in enumerate(content) if row.strip().lower() == "@data")
    d = pd.read_csv(
        io.StringIO("\n".join(content[start + 1 :])), na_values=["?"], header=None
    )
    return d.iloc[:, :64], _code(d.iloc[:, -1], (0, 1))


def _dota():
    df = pd.read_csv(_member(367, "dota2Train.csv"), header=None, dtype=np.int16)
    x = df.iloc[:, 4:].to_numpy()
    if not np.isin(x, [-1, 0, 1]).all():
        raise ValueError("Unknown draft code")
    keep = ((x == 1).sum(axis=1) == 5) & ((x == -1).sum(axis=1) == 5)
    return x[keep], _code(df.iloc[:, 0], (-1, 1))[keep]


def _scania():
    data = _member(421, "aps_failure_training_set.csv")
    while True:
        offset = data.tell()
        line = data.readline()
        if not line:
            raise ValueError("Missing header")
        if line.startswith(b"class,"):
            break
    data.seek(offset)
    d = pd.read_csv(data, na_values=["na"])
    return d.iloc[:, 1:], _code(d["class"], ("neg", "pos"))


def _sports():
    # UCI 450 uses SpreadsheetML despite the Excel .xls extension.
    table = ET.parse(_member(450, "features.xls")).find(".//{*}Table")
    rows = [
        [cell.findtext("{*}Data") for cell in line] for line in table.findall("{*}Row")
    ]
    if len(rows) != 1001 or any(len(r) != 62 for r in rows):
        raise ValueError("Unexpected sports article schema")
    d = _single(pd.DataFrame(rows[1:], columns=rows[0]), ["TextID", "URL"])
    features = ["totalWordsCount", *d.loc[:, "CC":"present1st2nd"].columns]
    return d[features], _code(d["Label"], ("objective", "subjective"))


def _twbank():
    d = pd.read_csv(_member(572, "data.csv"), encoding="utf-8-sig")
    fields = [c for c in d.columns if c != "Bankrupt?" and "flag" not in c.lower()]
    if len(fields) != 93:
        raise ValueError("Unexpected financial indicators")
    return d[fields], _code(d["Bankrupt?"], (0, 1))


def _crowdfund():
    d = pd.read_csv(
        _member(1025, "turkishCF.csv"), sep=";", encoding="utf-8-sig", dtype=str
    )
    d = _single(d, ["id", "proje_sahibi"])
    factors = {
        "platform_adi": (
            "arıkovanı",
            "buluşum",
            "crowdfon",
            "fonbulucu",
            "fongogo",
            "ideanest",
        ),
        "kitle_fonlamasi_turu": ("bağış", "ödül"),
        "fon_sekli": ("hepsi kalsın", "ya hep ya hiç"),
        "kategori": (
            "dans-performans",
            "diğer",
            "eğitim",
            "film-video-fotoğraf",
            "gıda-yeme-içme",
            "hayvanlar",
            "kültür-sanat",
            "moda",
            "müzik",
            "sağlık-güzellik",
            "sosyal sorumluluk",
            "spor",
            "tasarım",
            "teknoloji",
            "turizm",
            "yayıncılık",
            "çevre",
        ),
    }
    x = np.column_stack(
        [
            d[["yil", "hedef_miktari"]].to_numpy(dtype=float),
            *[_category(d[k], v) for k, v in factors.items()],
        ]
    )
    return x, _code(d["basari_durumu"], ("başarısız", "başarılı"))


def _roads23():
    factors = {
        "day_of_week": (1, 2, 3, 4, 5, 6, 7),
        "first_road_class": (1, 2, 3, 4, 5, 6),
        "road_type": (1, 2, 3, 6, 7, 12),
        "light_conditions": (1, 4, 5, 6),
        "weather_conditions": (1, 2, 3, 4, 5, 6, 7, 8),
        "road_surface_conditions": (1, 2, 3, 4, 5, 6, 7),
    }
    keys = ["collision_index", "location_easting_osgr", "location_northing_osgr"]
    df = pd.read_csv(
        CACHE / "roads23.csv", usecols=[*keys, *factors, "urban_or_rural_area", "time"]
    )
    d = _single(df, [keys[0], " ".join(keys[1:])])
    keep = d.urban_or_rural_area.isin([1, 2]) & d.time.str.fullmatch(
        r"(?:[01]\d|2[0-3]):[0-5]\d", na=False
    )
    for col, levels in factors.items():
        keep &= d[col].isin(levels)
    d = d.loc[keep]
    minute = d.time.str[:2].astype(int) * 60 + d.time.str[-2:].astype(int)
    return np.column_stack(
        [minute, *[_category(d[k], v) for k, v in factors.items()]]
    ), _code(d.urban_or_rural_area, (2, 1))


def _airports():
    d = pd.read_csv(
        CACHE / "airports.csv",
        usecols=[
            "id",
            "type",
            "scheduled_service",
            "elevation_ft",
            "latitude_deg",
            "longitude_deg",
        ],
    )
    d = _single(d, ["id", "latitude_deg longitude_deg"])
    d = d[d["type"].isin(["small_airport", "medium_airport", "large_airport"])]
    r = pd.read_csv(
        CACHE / "runways.csv",
        usecols=["id", "airport_ref", "length_ft", "width_ft", "lighted", "closed"],
    )
    r = _single(r, ["id"])
    r = r[r.closed == 0]
    runways = r.groupby("airport_ref", sort=False).agg(
        count=("id", "size"),
        length=("length_ft", "max"),
        width=("width_ft", "max"),
        lit=("lighted", "max"),
    )
    d = d.join(runways, on="id", how="inner", validate="1:1", sort=False)
    x = d[
        [
            "elevation_ft",
            "latitude_deg",
            "longitude_deg",
            "count",
            "length",
            "width",
            "lit",
        ]
    ]
    return x, _code(d.scheduled_service, ("no", "yes"))


def _prepare(i, name):
    x, y = globals()["_" + name]()
    x = np.ascontiguousarray(x, dtype=np.float64)
    y = np.asarray(y)
    if y.shape != (len(x),) or not np.isin(y, [0, 1]).all() or np.isinf(x).any():
        raise ValueError(f"{name}: wrong shape or invalid values")
    y = y.astype(np.int64)
    eligible = len(y)
    missing = int(np.isnan(x).sum())
    if name in SENSORS:
        if np.nanmin(x) <= MISSING:
            raise ValueError("Missing value code conflicts with existing values")
        x[np.isnan(x)] = MISSING
    else:
        valid = ~np.isnan(x).any(axis=1)
        x, y = x[valid], y[valid]
    n = len(x)
    separation = any(
        (x[y == j].max(axis=0) < x[y != j].min(axis=0)).any() for j in (0, 1)
    )
    order = np.random.default_rng([STREAM, i, 0]).permutation(n)
    # Equality of finite numeric profiles, normalizing signed zeros.
    x[x == 0] = 0
    records = x.view(np.dtype((np.void, x.itemsize * x.shape[1]))).ravel()
    _, first, group, size = np.unique(
        records[order], return_index=True, return_inverse=True, return_counts=True
    )
    positives = np.bincount(group.ravel(), weights=y[order])
    conflicts = int(((positives > 0) & (positives < size)).sum())
    keep = np.sort(order[first])
    if len(keep) > 3000:
        keep = np.sort(
            np.random.default_rng([STREAM, i, 1]).choice(keep, 3000, replace=False)
        )
    x, y = x[keep], y[keep]
    reasons = [
        label
        for label, bad in (
            ("separation", separation),
            ("size", len(y) < 328),
            ("columns", not 2 <= x.shape[1] <= 600),
            ("compression", 5 * len(size) < n),
            ("minority", np.bincount(y, minlength=2).min() < 10),
        )
        if bad
    ]
    stats = {
        "task": name,
        "eligible": eligible,
        "missing": missing,
        "complete": n,
        "unique": len(size),
        "conflicts": conflicts,
        "n": len(y),
        "p": x.shape[1],
        "ones": int(y.sum()),
        "sensitive": int(5 * len(size) < 4 * n),
        "high": int(x.shape[1] > 64),
        "status": "+".join(reasons) or "include",
        "sha256": sha256(
            x.astype("<f8").tobytes() + y.astype("i1").tobytes()
        ).hexdigest(),
    }
    return (name, x, y), stats


def _load(audit=False, names=None):
    seen = _earlier()
    registry = read()
    for filename in ["third_sources.csv", "third_stats.csv"]:
        for row in _csv(HERE.parent / "auto064" / filename):
            for key in ["name", "title", "source", "sha256"]:
                if key in row:
                    seen.update(
                        [row[key].casefold(), row[key].split("/")[-1].casefold()]
                    )
    sources = _csv(HERE / "panel_sources.csv")
    expected = _csv(HERE / "panel_stats.csv")
    if (
        tuple(dict.fromkeys(r["task"] for r in sources)) != TASKS
        or tuple(r["task"] for r in expected) != TASKS
    ):
        raise ValueError("Panel order changed")
    selected = (
        None if names is None else ({names} if isinstance(names, str) else set(names))
    )
    if selected is not None:
        ready = {r["task"] for r in expected if r["status"] == "include"}
        if selected - ready:
            raise ValueError(
                f"Unknown or unavailable tasks: {sorted(selected - ready)}"
            )
    for i, stats in enumerate(expected, 1):
        name = stats["task"]
        if selected is not None and name not in selected:
            continue
        if stats["status"] in {"pending", "unavailable"}:
            continue
        if not audit and stats["status"] != "include":
            continue
        aliases = {name, stats["sha256"]}
        for row in sources:
            if row["task"] == name:
                _files(row)
                aliases.update(
                    row[k].casefold()
                    for k in ("source", "title", "doi", "card", "sha256")
                    if row[k]
                )
        if aliases.intersection(seen) or blocked_families(registry, *aliases):
            raise ValueError(f"{name}: source overlap")
        seen.update(aliases)
        triple, result = _prepare(i, name)
        if {k: str(v) for k, v in result.items()} != stats:
            raise ValueError(f"{name}: preparation changed")
        yield triple, result


def panels(names=None):
    """Return eligible (task, float64 X, int64 y) in fixed order, optionally by name."""
    return [triple for triple, _ in _load(names=names)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit", action="store_true", help="Verify excluded tasks too"
    )
    for _, row in _load(parser.parse_args().audit):
        print(row["task"], row["status"], row["n"], row["p"], row["ones"])
