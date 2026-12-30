"""Blind public-source inputs for 182. No estimators or supervised encoding."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

SEED = 182011
CACHE = Path("outputs/field182/world")
SOURCES = {
    "sghdb": (
        "https://api-open.data.gov.sg/v1/public/api/datasets/d_23f946fa557947f93a8043bbef41dd09/poll-download",
        "c34838c68d0be84c4610344d15f90d9b06d01e640911052fe6e767fceadfa703"),
    "vancouver": (
        "https://opendata.vancouver.ca/api/explore/v2.1/catalog/datasets/parking-meters/exports/csv",
        "e3f0fc4e76af73de1e46adf35174a2cab903c3300b75408fefc8b4fbb05ef2c5"),
    "countries": (
        "https://api.worldbank.org/v2/country?format=json&per_page=500",
        "ba006d57b1fb243ff5a6d13a9fd1283e0a758ab6750cc4159eebbd454a98b462"),
    "worldbank": (
        "https://api.worldbank.org/v2/country/all/indicator/NY.GDP.MKTP.KD.ZG?format=json&per_page=20000&date=2000:2023",
        "048976412ebf7918f314083f405a0a7a232a5952b2333bd6c2402ff4745a9939"),
    "FP.CPI.TOTL.ZG": (
        "https://api.worldbank.org/v2/country/all/indicator/FP.CPI.TOTL.ZG?format=json&per_page=20000&date=2000:2023",
        "124e82ea86d302f27c331b0ba03a8d16bf75ea723fdf77bd31a9fc308c590495"),
    "NE.EXP.GNFS.ZS": (
        "https://api.worldbank.org/v2/country/all/indicator/NE.EXP.GNFS.ZS?format=json&per_page=20000&date=2000:2023",
        "d0a270df734b5a09bd4e11a755b3c6cb7728a123aa0c330b0d0cbb8670a10dac"),
    "NE.IMP.GNFS.ZS": (
        "https://api.worldbank.org/v2/country/all/indicator/NE.IMP.GNFS.ZS?format=json&per_page=20000&date=2000:2023",
        "65c820a57e70f28b0b4eaec67b5b89abc1b8ffa57b110d1fcc2c471b40a1ff84"),
    "NV.IND.TOTL.ZS": (
        "https://api.worldbank.org/v2/country/all/indicator/NV.IND.TOTL.ZS?format=json&per_page=20000&date=2000:2023",
        "72fd8c177f2c6e998a138511d2dc9aa2e9a3f428e6b9a7530c9d1264df7216a4"),
    "SP.POP.TOTL": (
        "https://api.worldbank.org/v2/country/all/indicator/SP.POP.TOTL?format=json&per_page=20000&date=2000:2023",
        "508f8b7a4af2127a6c2dc226e4e9e06bf2ca5f5d92979645e50cfdab9fb6b59c"),
    "f1.zip": (
        "https://github.com/f1db/f1db/releases/download/v2026.23.0/f1db-csv.zip",
        "4507ecb6ccdaba59a65432bcf2645bee9473a5d7ee04e70295c420a57a353780"),
    "frfest.csv": (
        "https://static.data.gouv.fr/resources/liste-des-festivals-en-france/20250827-132958/festivals-global-festivals-pl.csv",
        "d7289702cd5fc5f6ecb53d6b11dea499c06b2c61a836cc59f5a2fc1fb1734c27"),
    "frbuild.csv": (
        "https://opendata.paris.fr/api/explore/v2.1/catalog/datasets/commission-du-vieux-paris-adresses-instruites/exports/csv",
        "3280ea5c77cf698b7029b085553e28237205adae03f6286adc9dfc0493166415"),
    "parfilm.csv": (
        "https://opendata.paris.fr/api/explore/v2.1/catalog/datasets/lieux-de-tournage-a-paris/exports/csv",
        "57245ad3f2ce5c9084f2616bda6febf4e3482792e8cfd685dcf69e5f5a96f84c"),
    "monbuilding.csv": (
        "https://donnees.montreal.ca/dataset/d90eaf1b-2de8-43f0-923a-27a620ecdf41/resource/5232a72d-235a-48eb-ae20-bb9d501300ad/download/permis-construction.csv",
        "44ea7a4596169c7a8d58faaea87bd7e25fcf9e8db50bd57b754941c2075f87b8"),
}


def _source(name):
    url, digest = SOURCES[name]
    path = CACHE / name
    if not path.is_file():
        CACHE.mkdir(parents=True, exist_ok=True)
        if name == "sghdb":
            with urlopen(url, timeout=60) as response:
                url = json.load(response)["data"]["url"]
            if not url.startswith("https://"):
                raise ValueError("Invalid Singapore data URL")
        req = Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows 10; Win64; x64)"})
        tmp = None
        try:
            with urlopen(req, timeout=180) as response, NamedTemporaryFile(dir=CACHE, delete=False) as out:
                tmp = Path(out.name)
                while chunk := response.read(1024 * 1024):
                    out.write(chunk)
            _verify(tmp, digest, name)
            tmp.replace(path)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
    else:
        _verify(path, digest, name)
    return path


def _verify(path, digest, name):
    h = sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            h.update(chunk)
    if h.hexdigest() != digest:
        raise ValueError(f"{name} changed. Restore the snapshot with SHA-256 {digest}")


def _onehot(s, categories):
    if not s.isin(categories).all():
        raise ValueError("Unknown nominal level")
    return np.column_stack([s.eq(value).to_numpy() for value in categories])


def _coords(s):
    return s.str.split(",", expand=True).astype(float).to_numpy()


def _tiles(x, width):
    return pd.MultiIndex.from_arrays(np.floor(np.asarray(x) / width).T)


def _day(s):
    d = pd.to_datetime(s, format="%Y-%m-%d")
    return np.column_stack([d.dt.year, d.dt.month, d.dt.day, d.dt.day_of_week])


def _hdbfree():
    d = pd.read_csv(_source("sghdb")).dropna(subset=["x_coord", "y_coord"])
    if not d.car_park_no.is_unique or not d.free_parking.isin(
            ["NO", "SUN & PH FR 7AM-10.30PM", "SUN & PH FR 1PM-10.30PM"]).all():
        raise ValueError("Invalid HDB record")
    kind = _onehot(d.car_park_type, [
        "SURFACE CAR PARK", "MULTI-STOREY CAR PARK", "BASEMENT CAR PARK", "MECHANISED CAR PARK",
        "COVERED CAR PARK", "MECHANISED AND SURFACE CAR PARK", "SURFACE/MULTI-STOREY CAR PARK"])
    system = _onehot(d.type_of_parking_system, ["ELECTRONIC PARKING", "COUPON PARKING"])[:, 0]
    parts = [d.x_coord, d.y_coord, kind, system, d.car_park_decks, d.gantry_height]
    return parts, d.free_parking.ne("NO"), (_tiles(d[["x_coord", "y_coord"]], 1000), d.address)


def _vandusk():
    d = pd.read_csv(_source("vancouver"), sep=";")
    d = d.loc[d.service_status.eq("In Service")].dropna(subset=["time_limit_9am_6pm"])
    if not d.object_id.is_unique or d.post_feature_id.isna().any():
        raise ValueError("Duplicate meter record")
    d = d.sort_values("object_id").drop_duplicates("post_feature_id")
    geo = _coords(d.geo_point_2d)
    head = _onehot(d.meter_head, ["Pay Station", "Dual", "Twin", "Single", "Zone Only"])
    limit = _onehot(d.time_limit_9am_6pm, ["No Time Limit", "2 Hr", "3 Hr", "4 Hr", "30 Min", "13 Hr"])
    vehicle = _onehot(d.vehicle_type, ["Any Vehicle", "Accessibility", "Motorcycle", "Electric Vehicle"])
    rates = d[["rate_9am_6pm", "rate_6pm_10pm"]].apply(lambda s: s.str.removeprefix("$").astype(float))
    if rates.isna().any().any():
        raise ValueError("Missing tariff")
    keys = (_tiles(geo, 0.003), d.mobile_payment_number)
    return [geo, head, limit, vehicle], rates.iloc[:, 1] < rates.iloc[:, 0], keys


def _gdpdown():
    def records(key):
        info, rows = json.loads(_source(key).read_bytes())
        if info["pages"] != 1 or info["total"] != len(rows):
            raise ValueError("Incomplete WDI response")
        return rows

    exclude = {"USA", "GUM", "VIR", "ASM", "PRI", "MNP"}
    countries = {c["id"] for c in records("countries") if c["region"]["id"] != "NA"} - exclude
    table = []
    for key in ["worldbank", "FP.CPI.TOTL.ZG", "NE.EXP.GNFS.ZS", "NE.IMP.GNFS.ZS",
                "NV.IND.TOTL.ZS", "SP.POP.TOTL"]:
        rows = [(r["countryiso3code"], int(r["date"]) + (key != "worldbank"), r["value"])
                for r in records(key) if r["countryiso3code"] in countries]
        f = pd.DataFrame(rows, columns=["country", "year", key])
        f = f.set_index(["country", "year"])
        if not f.index.is_unique:
            raise ValueError("Duplicate economy and year")
        table.append(f)
    d = pd.concat(table, axis=1).dropna().sort_index().reset_index()
    return [d.year, *(d[k] for k in d.columns[3:])], d.worldbank < 0, d.country


def _racepoints():
    with ZipFile(_source("f1.zip")) as z:
        def read(name, cols):
            return pd.read_csv(z.open("f1db-" + name + ".csv"), usecols=cols)
        table = read("races-race-results", ["raceId", "gridPositionNumber", "points"])
        races = read("races", ["id", "year", "round", "courseLength", "circuitType", "turns", "circuitId"])
        tracks = read("circuits", ["id", "countryId"])
    eligible = tracks.loc[tracks.countryId.ne("united-states-of-america"), "id"]
    races = races.loc[races.year.between(2000, 2024) & races.circuitId.isin(eligible)]
    d = table.merge(races, left_on="raceId", right_on="id", validate="m:1")
    # F1DB leaves points blank on rows without a scoring award.
    d = d.loc[d.gridPositionNumber.gt(0)].dropna(subset=["turns", "courseLength", "circuitType"])
    d = d.drop_duplicates(["raceId", "gridPositionNumber"], keep=False)
    parts = [d.year, d["round"], d.courseLength, d.turns,
             _onehot(d.circuitType, ["RACE", "STREET", "ROAD"]), d.gridPositionNumber]
    return parts, d.points.fillna(0).gt(0), d.raceId


def _festmusic():
    d = pd.read_csv(_source("frfest.csv"), sep=";", dtype=str)
    key, label = "Identifiant", "Discipline dominante"
    year, period = "Année de création du festival", "Période principale de déroulement du festival"
    region = "Région principale de déroulement"
    seasons = ["avant-saison (1er janvier - 20 juin)", "saison (21 juin - 5 septembre)",
               "après-saison (6 septembre - 31 décembre)"]
    d[period] = d[period].str.lower()
    d[year] = pd.to_numeric(d[year].where(d[year].str.fullmatch(r"[0-9]{4}")), errors="coerce")
    # The ministry identifies 2019 as the reference year for festival eligibility.
    d = d.loc[~d[key].duplicated(keep=False) & d[year].between(1800, 2019) & d[period].isin(seasons)]
    d = d.dropna(subset=[key, label, region, "Géocodage xy", "Code Insee commune"])
    geo = _coords(d["Géocodage xy"])
    area = _onehot(d[region], [
        "Normandie", "Auvergne-Rhône-Alpes", "Centre-Val de Loire", "Bretagne", "Grand Est",
        "Île-de-France", "Provence-Alpes-Côte d'Azur", "Pays de la Loire", "Guadeloupe",
        "Hauts-de-France", "Occitanie", "Bourgogne-Franche-Comté", "Nouvelle-Aquitaine",
        "La Réunion", "Nouvelle-Calédonie", "Corse", "Guyane", "Martinique", "Polynésie française",
        "Mayotte", "Saint-Pierre-et-Miquelon", "Saint-Barthélemy"])
    keys = (d["Code Insee commune"], d.iloc[:, 0].str.casefold().str.strip())
    return [d[year], _onehot(d[period], seasons), geo, area], d[label].eq("Musique"), keys


def _parisvote():
    d = pd.read_csv(_source("frbuild.csv"), sep=";")
    d = d.dropna(subset=["resolution", "date_passage", "siecle_de_construction", "type_de_travaux_1"])
    if not d.resolution.isin(["Vœu", "Pas de résolution"]).all():
        raise ValueError("Unexpected resolution")
    d = d.drop_duplicates(["geo_point_2d", "date_passage", "type_de_travaux_1"], keep=False)
    century = d.siecle_de_construction.map(dict(XII=12, XV=15, XVI=16, XVII=17, XVIII=18, XIX=19, XX=20))
    kind = _onehot(d.type_de_travaux_1, [
        "Démolition partielle", "Décors", "Façade", "Surélévation", "Projet", "Démolition totale",
        "Circulations intérieures", "Restauration", "ITE", "Protection", "Fouilles", "Visite"])
    geo = _coords(d.geo_point_2d)
    return [_day(d.date_passage), geo, century, kind], d.resolution.eq("Vœu"), _tiles(geo, 0.003)


def _parisfilm():
    d = pd.read_csv(_source("parfilm.csv"), sep=";")
    if not d.id_lieu.is_unique or not d.type_tournage.isin(
            ["Long métrage", "Série TV", "Téléfilm", "Série Web"]).all():
        raise ValueError("Unexpected film record")
    d = d.loc[d.ardt_lieu.between(75001, 75020)].copy()
    title = d.nom_tournage.str.casefold().str.replace(r"\W+", "", regex=True)
    d["title"] = title
    d = d.drop_duplicates(["title", "geo_point_2d", "date_debut", "date_fin"], keep=False)
    span = (pd.to_datetime(d.date_fin) - pd.to_datetime(d.date_debut)).dt.days
    d = d.loc[span.ge(0)]
    # coord_x, coord_y change CRS in 2022. geo_point_2d is in degrees throughout.
    area = _onehot(d.ardt_lieu, range(75001, 75021))
    parts = [_coords(d.geo_point_2d), area, _day(d.date_debut), span.loc[d.index]]
    return parts, d.type_tournage.eq("Long métrage"), d.title


def _mtluse():
    cols = ["id_permis", "date_debut", "longitude", "latitude", "code_type_base_demande", "emplacement",
            "description_type_batiment"]
    d = pd.read_csv(_source("monbuilding.csv"), usecols=cols, low_memory=False)
    d = d.loc[d.date_debut.between("2015-01-01", "2024-12-31") &
              d.code_type_base_demande.isin(["TR", "CO"])].dropna()
    if not d.id_permis.is_unique:
        raise ValueError("Repeated permit")
    use = d.description_type_batiment.str.casefold()
    d = d.loc[use.isin(["résidentiel", "habitation", "commerce", "commercial"])]
    idx = np.sort(np.random.default_rng(SEED).choice(len(d), size=30000, replace=False))
    d = d.iloc[idx]
    parts = [d.longitude, d.latitude, _day(d.date_debut), d.code_type_base_demande.eq("TR")]
    keys = (_tiles(d[["longitude", "latitude"]], 0.005), d.emplacement.str.casefold().str.strip())
    return parts, use.loc[d.index].isin(["résidentiel", "habitation"]), keys


def _partition(keys):
    """External first, then internal on the remaining blocks, no target access."""
    ids, _ = pd.factorize(keys)
    if (ids < 0).any() or np.unique(ids).size < 3:
        raise ValueError("Invalid group identifier")
    rng = np.random.default_rng(SEED)
    folds = np.zeros(len(ids), dtype=np.int64)
    for code in (2, 1):
        active = folds == 0
        blocks, counts = np.unique(ids[active], return_counts=True)
        order = rng.permutation(len(blocks))
        sizes = np.cumsum(counts[order])[:len(order) - code]
        n = 1 + np.argmin(np.abs(sizes - active.sum() * .2))
        folds[np.isin(ids, blocks[order[:n]])] = code
    return folds


def _components(keys, x):
    """Union of repeated-entity and equal-profile constraints."""
    parents = np.arange(len(x))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for key in keys if isinstance(keys, tuple) else (keys,):
        ids, _ = pd.factorize(key)
        if len(ids) != len(x) or (ids < 0).any():
            raise ValueError("Missing block")
        first = {}
        for i, block in enumerate(ids):
            parents[root(i)] = root(first.setdefault(block, i))
    first = {}
    for i, row in enumerate(x):
        parents[root(i)] = root(first.setdefault(row.tobytes(), i))
    return np.array([root(i) for i in range(len(x))])


def _prepare(parts, target, keys):
    x = np.ascontiguousarray(np.column_stack(parts), dtype=np.float64) + 0.0
    y = np.asarray(target, dtype=np.int64)
    groups = np.repeat(np.arange(len(parts), dtype=np.int64),
                       [np.asarray(c).shape[1] if np.ndim(c) == 2 else 1 for c in parts])
    if not (1500 <= len(x) <= 35000 and len(x) == len(y)
            and 4 <= len(parts) <= 32 and x.shape[1] == len(groups) <= 80 and np.isfinite(x).all()):
        raise ValueError("Invalid design dimensions or entries")
    folds = _partition(_components(keys, x))
    profiles = pd.util.hash_pandas_object(pd.DataFrame(x), index=False).to_numpy()
    if sum(np.unique(profiles[folds == k]).size for k in range(3)) != np.unique(profiles).size:
        raise ValueError("Profile crosses folds")
    if any(not np.array_equal(np.unique(y[folds == k]), [0, 1]) for k in range(3)):
        raise ValueError("One-class split")
    return x, y, folds, groups


_BUILDERS = {
    "hdbfree": _hdbfree, "vandusk": _vandusk, "gdpdown": _gdpdown, "racepoints": _racepoints,
    "festmusic": _festmusic, "parisvote": _parisvote, "parisfilm": _parisfilm, "mtluse": _mtluse,
}
TASKS = tuple(_BUILDERS)


def load(name):
    """Return x, y, test, yt, tr, val, groups. Indices refer to the training table only."""
    if name not in TASKS:
        raise ValueError(f"Unknown task {name!r}")
    x, y, folds, groups = _prepare(*_BUILDERS[name]())
    train = folds != 2
    tr, val = (np.flatnonzero(folds[train] == k).astype(np.int64) for k in (0, 1))
    return x[train], y[train], x[~train], y[~train], tr, val, groups
