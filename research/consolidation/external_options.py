"""Seven non-UCI options for H. Only the data custodian may stage or parse real inputs.

Nothing runs on import. Do not fetch before locking the source list and protocol.
stage() writes local, untracked, immutable input snapshots. roles() verifies them
and returns arguments for data.save_roles("H", **item); never pass these to fit.
"""
from __future__ import annotations

import hashlib
import re
import tempfile
import warnings
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .data import PLAN, SEED, safe_roles

PRIORITY = ("vanpave", "frdnb", "bselpower", "melbtree", "frdg", "plnwater", "brurack")
FISCAL = """
cft cf1 cf12 cf17 cf18 cf180 cf1822 cf19 cf2 cf216 cf219 cf229 cf23 cf24 cf3 cf4 cf41
cf411 cf413 cf414 cf4183 cf42 cf424 cf429 cf43 cf44 cf45 cf46 cf47 cf471 cf475 cf48
cf481 cf4811 cf4812 cf4813 cf4815 cf4816 cf4817 cf482 cf4821 cf483 cf5 cf51 cf52 cf57
cf58 cf588 cf6 cf61 cf621 cf622 cf628 cf65 cf66 cf67 cf68 cf7 pft pf1 pf12 pf16 pf161
pf1619 pf187 pf19 pf2 pf22 pf221 pf2211 pf2212 pf2213 pf2214 pf2216 pf2217 pf2218
pf2219 pf222 pf23 pf231 pf2311 pf232 pf233 pf234 pf235 pf236 pf237 pf2382 pf23822
pf23828 pf24 pf2413 pf243 pf244 pf245 pf25 pf251 pf2511 pf25111 pf251111 pf25112
pf25118 pf2512 pf25121 pf25122 pf25123 pf25124 pf252 pf2521 pf253 pf2531 pf25311
pf25312 pf25313 pf25314 pf2532 pf25321 pf25322 pf25323 pf25324 pf2533 pf25331 pf25332
pf254 pf2541 pf2542 pf255 pf2551 pf2552 pf2553 pf258 pf2581 pf3 pf31 pf310 pf3101 pf32
pf321 pf322 pf323 pf325 pf328 pf33 pf3311 pf332 pf3321 pf3322 pf3323 pf333 pf3331
pf3339 pf334 pf335 pf337 pf3372 pf3373 pf39 pf391 pf3911 pf3912 pf3913 pf3914 pf3915
pf3916 pf3917 pf3918 pf392 pf398 pf4 pf42 pf44 pf45 pf47 pf48 pf5 pf57 pf58 pf6 pf61
pf63 pf65 pf66 pf67 pf68 pf9 pf91 pf911 pf96 pf97
""".split()
SCHEMA = {
    # portal, dataset, selected fields, integer fields, continuous fields
    "vanpave": ("opendata.vancouver.ca", "pavement-condition-rating-2023",
                "object_id street_name local_area pci_rating street_class bike_route bus_route length_m geo_point_2d",
                "object_id length_m", ""),
    "frdnb": ("data.education.gouv.fr", "fr-en-dnb-par-etablissement",
              "session numero_d_etablissement code_departement type_d_etablissement "
              "secteur_d_enseignement code_region inscrits presents admis admis_sans_mention "
              "nombre_d_admis_mention_ab admis_mention_bien admis_mention_tres_bien",
              "inscrits presents admis admis_sans_mention nombre_d_admis_mention_ab "
              "admis_mention_bien admis_mention_tres_bien", ""),
    "bselpower": ("data.bs.ch", "100245", "time stromverbrauch", "", "stromverbrauch"),
    "melbtree": ("data.melbourne.vic.gov.au", "trees-with-species-and-dimensions-urban-forest",
                 "com_id scientific_name genus family latitude longitude precinct "
                 "located_in diameter_breast_height", "diameter_breast_height", "latitude longitude"),
    "frdg21": ("data.economie.gouv.fr",
               "agregats-comptables-des-collectivites-et-des-etablissements-publics-locaux-2021",
               "siren ident ndept ctype cstyp nomen cacti secteur " + " ".join(FISCAL), "", " ".join(FISCAL)),
    "frdg23": ("data.economie.gouv.fr",
               "agregats-comptables-des-collectivites-et-des-etablissements-publics-locaux-2023",
               "siren ident cft pft", "", "cft pft"),
    "plnwater": ("data.laregion.fr", "pln-suivi-en-continu-de-la-qualite-de-leau",
                 "date station pression_dbar temperature_degc salinite_psu oxygene oxygene_mg_l turbidite_ntu", "",
                 "pression_dbar temperature_degc salinite_psu oxygene oxygene_mg_l turbidite_ntu"),
    "brurack": ("opendata.brussels.be", "places-de-parking-velos-rencensees-par-parking-brussels-vbx",
                "gid capacity geo_point_2d type operator situation cover",
                "gid capacity type operator situation cover", ""),
}


def sources(task):
    if task not in PRIORITY:
        raise ValueError("Unregistered source")
    result = {}
    for key in (("frdg21", "frdg23") if task == "frdg" else (task,)):
        host, dataset, columns, _, _ = SCHEMA[key]
        options = ",".join(columns.split()) + "&use_labels=false&delimiter=%3B"
        if key == "frdnb":
            options += "&where=session%20in%20%28%272018%27%2C%272019%27%29"
        result[key] = f"https://{host}/api/explore/v2.1/catalog/datasets/{dataset}/exports/csv?select={options}"
    return result


def _digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def stage(task, folder):
    """Custodian only. Repeatable after an interrupted transfer. Never replace an existing file."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for key, url in sources(task).items():
        target = folder / f"{key}.csv"
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=folder) as temp:
                path = Path(temp)/"download.csv"
                with urlopen(url, timeout=180) as src, path.open("wb") as dest:
                    if src.status != 200 or src.headers.get_content_type() != "text/csv":
                        raise ValueError(f"{key} did not return CSV")
                    while block := src.read(1024**2):
                        dest.write(block)
                        if dest.tell() > 512*1024**2:
                            raise ValueError("Unexpected export size")
                if path.stat().st_size == 0:
                    raise ValueError("Empty export")
                target.hardlink_to(path)
        hashes[key] = _digest(target)
    return hashes


def _read(key, path, digest):
    if not re.fullmatch(r"[a-f0-9]{64}", digest) or _digest(path) != digest:
        raise ValueError(f"{key}: changed input")
    _, _, fields, integers, floats = SCHEMA[key]
    numeric = integers.split() + floats.split()
    types = {f: ("float64" if f in numeric else "string") for f in fields.split()}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", pd.errors.ParserWarning)
            table = pd.read_csv(path, sep=";", encoding="utf-8-sig", dtype=types,
                                keep_default_na=False, na_values=[""], index_col=False,
                                on_bad_lines="error")
    except (ValueError, UnicodeError, pd.errors.ParserWarning):
        # Keep raw values out of the public job ledger.
        raise ValueError(f"{key}: malformed source data") from None
    if table.empty or sorted(table) != sorted(types):
        raise ValueError(f"{key}: wrong schema or empty table")
    if numeric and np.isinf(table[numeric].to_numpy()).any():
        raise ValueError(f"{key}: infinite numeric value")
    for name in integers.split():
        if (table[name].dropna() % 1 != 0).any():
            raise ValueError(f"{key}: non-integral field {name}")
    for name in fields.split():
        if name not in numeric:
            table[name] = table[name].str.strip().replace("", pd.NA)
    return table


def _coordinates(frame):
    coords = frame["geo_point_2d"].str.extract(
        r"^\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*$").astype(float)
    if coords.isna().any(axis=None) or not (coords[0].abs().le(90) & coords[1].abs().le(180)).all():
        raise ValueError("Malformed geolocation")
    return frame.assign(latitude=coords[0], longitude=coords[1])


def _unique(frame, keys):
    if frame[keys].isna().any(axis=None) or frame.duplicated(keys).any():
        raise ValueError("Missing or repeated source unit")
    return frame.sort_values(keys).reset_index(drop=True)


def _sample(frame, cap):
    # Input order is canonical by unit. No stratification on outcomes when limiting expense.
    if len(frame) <= cap:
        return frame
    return frame.iloc[np.sort(np.random.default_rng(SEED).choice(len(frame), cap, replace=False))]


def _spatial(task, frame):
    key = dict(vanpave="object_id", melbtree="com_id", brurack="gid")[task]
    df = _unique(frame, [key])
    if task == "vanpave":
        df = _coordinates(df.dropna(subset=["geo_point_2d", "street_name", "pci_rating"]))
        grade = df.pci_rating.str.casefold().str.replace(r"\s+", " ", regex=True)
        if not grade.isin(["very good", "good", "fair", "poor", "very poor"]).all():
            raise ValueError("Unknown PCI category")
        y = grade.isin(["fair", "poor", "very poor"])
        cats = ["local_area", "street_class", "bike_route", "bus_route"]
        return df[cats+["length_m", "latitude", "longitude"]], y, cats, df.street_name.str.casefold()
    if task == "melbtree":
        df = df.dropna(subset=["latitude", "longitude", "diameter_breast_height"])
        if not (df.latitude.abs().le(90) & df.longitude.abs().le(180)).all():
            raise ValueError("Invalid tree location")
        df = _sample(df[df.diameter_breast_height.gt(0)], 12000)
        cats = ["scientific_name", "genus", "family", "precinct", "located_in"]
        y = df.diameter_breast_height.ge(30)
    else:
        df = _coordinates(df.dropna(subset=["geo_point_2d", "capacity"]))
        df = df[df.capacity.gt(0)]
        cats = ["type", "operator", "situation", "cover"]
        y = df.capacity.ge(8)
    block = (np.floor(200*df.latitude).astype(int).astype(str) + "/" +
             np.floor(200*df.longitude).astype(int).astype(str))
    return df[cats+["latitude", "longitude"]], y, cats, block


def _schools(frame):
    uid = "numero_d_etablissement"
    if not frame.session.isin(["2018", "2019"]).all():
        raise ValueError("Unexpected DNB years")
    df = _unique(frame, [uid, "session"])
    old = df[df.session.eq("2018")].dropna(subset=["code_departement"])
    new = df.loc[df.session.eq("2019"), [uid, "admis", "presents"]].dropna()
    df = old.merge(new, on=uid, suffixes=("", "_next"), validate="one_to_one")
    df = df[df.presents_next.gt(0)]
    if not df.admis_next.between(0, df.presents_next).all():
        raise ValueError("Impossible exam counts")
    cats = ["type_d_etablissement", "secteur_d_enseignement", "code_region"]
    columns = cats + SCHEMA["frdnb"][3].split()
    return df[columns], 10*df.admis_next >= 9*df.presents_next, cats, df.code_departement


def _finance(a, b):
    # One budget per legal entity, selected by its prior identifier before linking outcomes.
    keys = ["siren", "ident"]
    old = _unique(a.dropna(subset=keys+["ndept"]), keys).drop_duplicates("siren", keep="first")
    new = _unique(b.dropna(subset=keys), keys)
    df = old.merge(new, on=keys, suffixes=("", "_next"), validate="one_to_one")
    df = _sample(df.dropna(subset=["cft_next", "pft_next"]), 4500)
    cats = ["ctype", "cstyp", "nomen", "cacti", "secteur"]
    return df[cats+FISCAL], df.cft_next > df.pft_next, cats, df.ndept


def _temporal(task, frame):
    if task == "bselpower":
        df = frame.copy()
        df["day"] = pd.to_datetime(df.time, format="%Y-%m-%d", errors="raise", utc=True)
        df = _unique(df, ["day"])
        df = df[df.day < pd.Timestamp("2026-01-01", tz="UTC")].copy()
        df["prev"] = df.stromverbrauch.shift()
        df = df[df.day.diff().eq(pd.Timedelta(days=1))].dropna(subset=["prev", "stromverbrauch"])
        y = df.stromverbrauch.gt(df.prev)
        # No lagged demand values pass to a predictor, including prior query observations.
        x = pd.DataFrame(dict(year=df.day.dt.year, month=df.day.dt.month,
                              day=df.day.dt.day, weekday=df.day.dt.day_of_week))
    else:
        df = frame.copy()
        df["instant"] = pd.to_datetime(df.date, format="ISO8601", errors="raise", utc=True)
        df = _unique(df, ["instant", "station"])
        df = df[df.instant.dt.year.between(2019, 2021)].copy()
        df["day"] = df.instant.dt.floor("D")
        df["hour"] = df.instant.dt.hour
        # First record irrespective of the recorded value for the target.
        df = df.drop_duplicates(["station", "day", "hour"])
        df = df[df.hour.isin([0, 6, 12, 18])].dropna(subset=["turbidite_ntu"])
        df = df[df.turbidite_ntu.ge(0)]
        x = df[["pression_dbar", "temperature_degc", "salinite_psu", "oxygene", "oxygene_mg_l",
                "hour"]].assign(month=df.day.dt.month)
        y = df.turbidite_ntu.gt(5)
    days = (df.day - pd.Timestamp("1970-01-01", tz="UTC")).dt.days.to_numpy(dtype=np.int64)
    return x, y, [], days


def _encode(frame, cats):
    x = np.empty(frame.shape, dtype=np.float64)
    for j, field in enumerate(frame):
        if field in cats:
            # Opaque keys only, never feed their ordering to the models.
            ids = pd.factorize(frame[field], sort=True)[0].astype(float)
            ids[ids < 0] = np.nan
            x[:, j] = ids
        else:
            x[:, j] = frame[field].to_numpy(dtype=float)
    if np.isinf(x).any() or np.isnan(x).all(axis=1).any():
        raise ValueError("Invalid feature vector")
    bits = np.array(x, order="C", dtype="<f4")
    bits[bits == 0] = 0
    bits[np.isnan(bits)] = np.nan
    ids = np.unique(bits.view(f"V{bits.strides[0]}").ravel(), return_inverse=True)[1].ravel()
    return x, ids


def _components(groups, profiles):
    """Union all shared source units and all exact feature collisions before any split."""
    ids, _ = pd.factorize(np.asarray(groups), sort=True)
    if np.any(ids < 0):
        raise ValueError("Undefined block")
    parents = np.arange(len(np.unique(ids)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    first = {}
    for unit, profile in zip(ids, profiles, strict=True):
        a, b = find(unit), find(first.setdefault(profile, unit))
        if a != b:
            parents[max(a, b)] = min(a, b)
    return np.array([find(i) for i in ids], dtype=np.int64)


def _windows(days, profiles):
    levels = np.unique(days)
    if len(levels) < 80:
        raise ValueError("Too few distinct dates")
    i, j, k = (len(levels)*p//10 for p in (6, 7, 8))
    # Three entire omitted days before every boundary. Purge earlier profile duplicates.
    blocks = [levels[:i], levels[i:j], levels[j:k], levels[k:]]
    seen = set()
    for r in (3, 2, 1, 0):
        these = blocks[r]
        if r < 3:
            these = these[these < levels[[i, j, k][r]] - 3]
            repeated = days[np.isin(profiles, list(seen))]
            these = np.setdiff1d(these, repeated)
        seen.update(profiles[np.isin(days, these)])
        blocks[r] = these
    half = min(len(blocks[1]), len(blocks[2]))
    if not half:
        raise ValueError("No validation periods")
    # adapters.split_valid uses the midpoint of the sorted distinct time levels.
    blocks[1] = blocks[1][-half:]
    blocks[2] = blocks[2][:half]
    idx = [np.flatnonzero(np.isin(days, b)) for b in blocks]
    return [idx[0], np.concatenate(idx[1:3]), idx[3]]


def _check(item, profiles):
    from .adapters import split_valid

    train, val, test = item["parts"]
    y, group, time = item["y"], item["group"], item.get("time")
    if len(train) < 200 or len(test) < 100:
        raise ValueError("Insufficient number of training or query observations")
    if np.bincount(y[train], minlength=2).min() < 20:
        raise ValueError("Insufficient training support")
    if len(np.unique(group[val])) < 2:
        raise ValueError("Insufficient validation blocks")
    valid = dict(g=group[val])
    if time is not None:
        valid["time"] = time[val]
    stop, cal = split_valid(valid, PLAN["seed"]+item["fold"])
    parts = [train, val[stop], val[cal], test]
    safe_roles([group[r] for r in parts])
    safe_roles([profiles[r] for r in parts])
    if time is not None:
        safe_roles([time[r] for r in parts], [time[r] for r in parts])
        if any(time[b].min() - time[a].max() < 4 for a, b in zip(parts, parts[1:])):
            raise ValueError("Temporal gap")
    for p in parts[1:3]:
        if len(p) < 30 or len(np.unique(y[p])) != 2:
            raise ValueError("Insufficient support in a validation half")
    # Never filter a query on its class counts. The standard one-class score applies.


def roles(task, folder, hashes):
    """Verify local bytes and construct all folds before committing any role arrays."""
    if set(hashes) != set(sources(task)):
        raise ValueError("Wrong input manifest")
    frames = {k: _read(k, Path(folder)/(k+".csv"), hashes[k]) for k in sources(task)}
    temporal = task in ("bselpower", "plnwater")
    if temporal:
        data = _temporal(task, frames[task])
    elif task == "frdnb":
        data = _schools(frames[task])
    elif task == "frdg":
        data = _finance(frames["frdg21"], frames["frdg23"])
    else:
        data = _spatial(task, frames[task])
    frame, response, cats, group = data
    if len(frame) < 360 or not frame.index.equals(response.index) or response.isna().any():
        raise ValueError("Insufficient data or unpaired response")
    y = response.to_numpy(dtype=np.int64)
    x, profiles = _encode(frame, cats)
    meta = dict(task=task, x=x, y=y, fields=list(frame),
                cats=[j for j, field in enumerate(frame) if field in cats])
    if temporal:
        items = [dict(meta, group=group, time=group, fold=0, parts=_windows(group, profiles))]
    else:
        group = _components(group, profiles)
        outer = StratifiedGroupKFold(3, shuffle=True, random_state=SEED)
        items = []
        for j, (pool, test) in enumerate(outer.split(x, y, group)):
            inner = StratifiedGroupKFold(5, shuffle=True, random_state=SEED+j+1)
            train, val = next(inner.split(x[pool], y[pool], group[pool]))
            items.append(dict(meta, group=group, fold=j, parts=[pool[train], pool[val], test]))
    for item in items:
        _check(item, profiles)
    return items
