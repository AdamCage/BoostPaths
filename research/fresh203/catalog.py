"""Panel 203. External economic, transport and administrative records. No model fitting."""
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET
from zipfile import ZipFile
import gzip

import numpy as np
import pandas as pd


CACHE = Path("outputs/fresh203/catalog")
SEED = 203011
SOURCES = {
    "caa23": (
        "https://www.caa.co.uk/Documents/Download/10303/ffbf3cdf-a6ff-4501-a1e0-d91d8e39be59/1574",
        "e9c12166a7b567ec38c23538b1f9e233addaec9a1b1629f70ff813188fba5865"),
    "caa24": (
        "https://www.caa.co.uk/Documents/Download/12040/43d8c177-ce46-40bd-9b0a-ac45f3bdaaec/1652",
        "edd6a7c49c4c985768c9a419011571ae2104df5131c20eef623294fa89846757"),
    "mel": (
        "https://data.melbourne.vic.gov.au/api/explore/v2.1/catalog/datasets/buildings-with-name-age-size-accessibility-and-bicycle-facilities/exports/csv?select=block_id,property_id,base_property_id,clue_small_area,construction_year,refurbished_year,number_of_floors_above_ground,predominant_space_use,accessibility_type,bicycle_spaces,has_showers,longitude,latitude&where=census_year%3Ddate%272023-01-01%27",
        "1c9e0c091f4e18221b20c420763b4081e352c01555f94735429913076556842a"),
    "madrid": (
        "https://datos.madrid.es/dataset/209548-0-censo-locales-historico/resource/209548-18-censo-locales-historico-csv/download/209548-18-censo-locales-historico-csv.csv",
        "f6f1883744c0bcc2c847498269de47700f8eb5bb860dc58711180ea7968403f9"),
    "cnc": (
        "https://www.cnc.fr/documents/36995/158946/exploitation+-+liste+des+%C3%A9tablissements+actifs+-.xlsx/785df5b6-8c1d-fd61-6a72-548ecafa382a",
        "513a71e15ef574293fdc2178ebee7140aadcb11ecd20e0c7cd8bb8f231298383"),
    "contract": (
        "https://opendata.paris.fr/api/explore/v2.1/catalog/datasets/liste-des-marches-de-la-collectivite-parisienne/exports/csv?select=annee_de_notification,num_marche,nature_du_marche,fournisseur_siret,montant_min,montant_max,date_de_notification,date_de_debut,date_de_fin,duree_du_marche_en_jours,perimetre_financier,categorie_d_achat_cle",
        "0436689e4af6cb91290a61f471a59f9184f77c22dd6eb00726dbfb69f4e2d9eb"),
    "vote": (
        "https://opendata.paris.fr/api/explore/v2.1/catalog/datasets/budget-participatif_operations-projets-gagnants-realisations/exports/csv?select=identifiant_operation,edition,thematique,direction_pilote_operation,type_financement_operation,arrondissement_operation,longitude,latitude,operation_q_pop,avancement_operation,identifiant_projet_gagnant,budget_global_projet_gagnant,echelle_bp",
        "2f70a2b1808c6e86d66bf9e0fce43a4c8e43f9ad29251644ca8fbce00e1df42e"),
    "work": (
        "https://opendata.paris.fr/api/explore/v2.1/catalog/datasets/historique-chantiers-a-paris-en-2024/exports/csv?select=num_emprise,cp_arrondissement,date_debut,date_fin,chantier_categorie,moa_principal,surface,localisation_detail,localisation_stationnement,demande_cite_id,chantier_cite_id,geo_point_2d",
        "81b18794e9c4f48a741b3d8882968dc6a7de462af937647628e9979e49eda133"),
    "bikeidf": (
        "https://data.iledefrance-mobilites.fr/api/explore/v2.1/catalog/datasets/stationnement-velo-en-ile-de-france/exports/csv?select=geo_point_2d,date_modif,insee_com,capacite,type,couvert,acces,payant,surveille,osm_id",
        "702223c0326536e3a344b105274a76d2b5698e92d4477e67aa886a2aca001b81"),
    "orr": (
        "https://dataportal.orr.gov.uk/media/1909/table-1410-passenger-entries-and-exits-and-interchanges-by-station.csv",
        "29f43e98930897e3c9bbfc12a3894e9fe0b7e20052e8a0eaf217ac56e5916fe3"),
}


def _source(name):
    url, digest = SOURCES[name]
    path = CACHE / name
    if path.is_file():
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name} changed. Restore the snapshot with SHA-256 {digest}")
        return path
    CACHE.mkdir(parents=True, exist_ok=True)
    req = Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows 10; Win64; x64)"})
    with urlopen(req, timeout=120) as response:
        blob = response.read()
    if blob.startswith(b"\x1f\x8b"):
        blob = gzip.decompress(blob)
    if sha256(blob).hexdigest() != digest:
        raise ValueError(f"{name} changed. Restore the snapshot with SHA-256 {digest}")
    with NamedTemporaryFile(dir=CACHE, delete=False) as out:
        tmp = Path(out.name)
        out.write(blob)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def _read(name):
    return pd.read_csv(_source(name), sep=";", low_memory=False)


def _sample(d):
    if len(d) <= 12000:
        return d
    return d.iloc[np.sort(np.random.default_rng(SEED).choice(len(d), size=12000, replace=False))]


def _day(s):
    v = pd.to_datetime(s, format="%Y-%m-%d")
    return np.column_stack([v.dt.year, v.dt.month, v.dt.day, v.dt.day_of_week])


def _coords(s):
    return s.str.split(",", expand=True).astype(float).to_numpy()


def _airlinks():
    # A row describes a reporting airport / destination / airline / service combination.
    a, b = [pd.read_csv(_source(k)) for k in ("caa23", "caa24")]
    keys = ["reporting_airport", "origin_destination_country", "origin_destination",
            "airline_name", "scheduled_charter"]
    for year, d in ((2023, a), (2024, b)):
        if not d.reporting_period.eq(year).all() or d[keys].isna().any().any() or d.duplicated(keys).any():
            raise ValueError("CAA reporting unit")
    countries = ("SPAIN", "FRANCE", "ITALY", "GREECE", "GERMANY", "POLAND", "IRISH REPUBLIC",
                 "PORTUGAL(EXCLUDING MADEIRA)", "NETHERLANDS", "NORWAY", "SWITZERLAND",
                 "AUSTRIA", "FINLAND", "ROMANIA", "CROATIA", "DENMARK", "BULGARIA", "SWEDEN",
                 "CZECH REPUBLIC", "ICELAND", "BELGIUM", "HUNGARY", "MALTA", "LITHUANIA")
    d = a[a.origin_destination_country.isin(countries) & a.number_flights_matched.ge(12)]
    future = pd.MultiIndex.from_frame(b.loc[b.number_flights_matched > 0, keys])
    active = pd.MultiIndex.from_frame(d[keys]).isin(future)
    stats = ["number_flights_matched", "actual_flights_unmatched", "number_flights_cancelled",
             "flights_more_than_15_minutes_early_percent", "flights_15_minutes_early_to_1_minute_early_percent",
             "flights_0_to_15_minutes_late_percent", "flights_between_16_and_30_minutes_late_percent",
             "flights_between_31_and_60_minutes_late_percent", "flights_between_61_and_120_minutes_late_percent",
             "flights_between_121_and_180_minutes_late_percent", "flights_between_181_and_360_minutes_late_percent",
             "flights_more_than_360_minutes_late_percent", "average_delay_mins"]
    fields = [d.reporting_airport, d.origin_destination_country, d.scheduled_charter, *(d[k] for k in stats)]
    return fields, active, (pd.MultiIndex.from_frame(d[keys[1:3]]),)


def _railchange():
    d = pd.read_csv(_source("orr"))
    if d.shape != (2595, 18) or not d.iloc[:, 13].is_unique or d.columns[6] != "Interchanges":
        raise ValueError("ORR 1410 schema")
    cols = [1, 2, 3, 6, 8]
    d = d[~d.iloc[:, cols + [7, 15, 16]].isin(["[z]", "[x]"]).any(axis=1)]
    a, b, c, interchanges, main = [d.iloc[:, i].str.replace(",", "", regex=False).astype(int) for i in cols]
    return [a, b, c, main, d.Region, d["Station facility owner"]], interchanges.gt(0), (d.iloc[:, 7],)


def _melcycle():
    d = _read("mel")
    names = ["clue_small_area", "construction_year", "number_of_floors_above_ground",
             "predominant_space_use", "longitude", "latitude"]
    keys = ["block_id", "base_property_id"]
    d = d[~d.property_id.duplicated(keep=False)].dropna(subset=names + keys + ["bicycle_spaces"])
    d = d[d.construction_year.le(2023) & d.number_of_floors_above_ground.gt(0) & d.bicycle_spaces.ge(0)]
    return [d[k] for k in names], d.bicycle_spaces.gt(0), tuple(d[k] for k in keys)


def _terrace():
    d = _read("madrid")
    if not d.id_terraza.is_unique or set(d.desc_periodo_terraza) != {"Anual", "Estacional"}:
        raise ValueError("Terrace period")
    d = d[(d.coordenada_x_local > 0) & (d.coordenada_y_local > 0) & d.desc_situacion_terraza.eq("Abierta")]
    # Only seasonal capacity is common to both permit classes. No rest-of-year columns.
    fields = [d.desc_distrito_local.str.strip(), d.clase_vial_edificio.str.strip(),
              d.coordenada_x_local, d.coordenada_y_local, d.desc_tipo_acceso_local.str.strip(),
              d.desc_ubicacion_terraza.str.strip(), d.tipo_suelo_desc, d.Superficie_ES,
              d.mesas_es, d.sillas_es, d.sombrillas_es]
    return fields, d.desc_periodo_terraza.eq("Estacional"), (d.id_barrio_local, d.id_local, d.id_ndp_edificio)


def _cinemas(path, year):
    with ZipFile(path) as book:
        wb = ET.fromstring(book.read("xl/workbook.xml"))
        sheets = [item.attrib["name"] for item in wb.find("{*}sheets")]
        number = sheets.index(str(year)) + 1
        names = ["".join(el.itertext()) for el in ET.fromstring(book.read("xl/sharedStrings.xml"))]
        xml = ET.fromstring(book.read(f"xl/worksheets/sheet{number}.xml"))
        data = []
        for row in xml.find("{*}sheetData"):
            fields = {}
            for c in row:
                v = c.findtext("{*}v")
                if v is not None:
                    fields[c.get("r")[0]] = names[int(v)] if c.get("t") == "s" else v
            if fields.get("A", "").isdigit():
                data.append(fields)
    return pd.DataFrame(data)


def _screenkeep():
    # Department groups follow the thirteen metropolitan regions. No venue name or identifier as input.
    old, new = [_cinemas(_source("cnc"), y) for y in (2019, 2025)]
    if not old.A.is_unique or not new.A.is_unique or (len(old), len(new)) != (2045, 2060):
        raise ValueError("CNC registration")
    areas = ("01 03 07 15 26 38 42 43 63 69 73 74", "21 25 39 58 70 71 89 90", "22 29 35 56",
             "18 28 36 37 41 45", "2A 2B", "08 10 51 52 54 55 57 67 68 88", "02 59 60 62 80",
             "75 77 78 91 92 93 94 95", "14 27 50 61 76", "16 17 19 23 24 33 40 47 64 79 86 87",
             "09 11 12 30 31 32 34 46 48 65 66 81 82", "44 49 53 72 85", "04 05 06 13 83 84")
    mapping = {key: str(i) for i, area in enumerate(areas) for key in area.split()}
    d = old.dropna(subset=list("ACDEGHI"))
    fields = [d.C.astype(int), d.D.astype(int), d.E.str[:2].map(mapping), d.G, d.H, d.I]
    return fields, d.A.isin(new.A), (d.E,)


def _minterms():
    d = _read("contract")
    unique = ~d.num_marche.duplicated(keep=False)
    d = d[unique & d.annee_de_notification.between(2018, 2025) & d.duree_du_marche_en_jours.gt(0)
          & d.fournisseur_siret.str.fullmatch(r"[0-9]{14}") & d.categorie_d_achat_cle.str.fullmatch(r"[0-9]{4}")]
    fields = [_day(d.date_de_notification), _day(d.date_de_debut), d.duree_du_marche_en_jours,
              d.nature_du_marche, d.perimetre_financier, d.categorie_d_achat_cle.str[:2]]
    return fields, d.montant_min.gt(0), (d.fournisseur_siret.str[:9],)


def _civicdone():
    d = _read("vote")
    if not d.identifiant_operation.is_unique:
        raise ValueError("Repeated budget operation")
    d = d[d.arrondissement_operation.between(75001, 75020)
          & ~d.thematique.isin(["Sport", "Prévention et sécurité", "Santé"])]
    fields = [d.edition, d.thematique, d.arrondissement_operation.astype(str), d.longitude, d.latitude,
              d.budget_global_projet_gagnant, d.echelle_bp]
    return fields, d.avancement_operation.eq("FIN"), (d.identifiant_projet_gagnant,)


def _streetsite():
    d = _read("work")
    if not d.num_emprise.is_unique:
        raise ValueError("Repeated street footprint")
    d = d.dropna(subset=["cp_arrondissement", "geo_point_2d", "localisation_detail"])
    d = d[d.cp_arrondissement.str.fullmatch(r"750(?:0[1-9]|1\d|20)") & d.surface.gt(0)
          & d.date_debut.le(d.date_fin) & d.moa_principal.ne("PERSONNE PHYSIQUE")]
    d = _sample(d)
    fields = [d.cp_arrondissement, _day(d.date_debut), _day(d.date_fin), d.chantier_categorie,
              d.moa_principal, d.surface, _coords(d.geo_point_2d)]
    return fields, d.localisation_detail.str.contains("EMPRISE_CHAUSSEE"), (d.chantier_cite_id, d.demande_cite_id)


def _rackroof():
    d = _read("bikeidf")
    # Omit shelters, buildings and lockers which already imply a roof.
    d = d[~d.osm_id.duplicated(keep=False) & d.type.isin(["arceaux", "ratelier", "ancrage"])
          & d.capacite.gt(0) & d.insee_com.floordiv(1000).ne(75)]
    d = _sample(d)
    fields = [_coords(d.geo_point_2d), d.capacite, d.type, d.acces, d.payant, d.surveille]
    return fields, d.couvert.eq("OUI"), (d.insee_com,)


def _blocks(fields, keys):
    """Transitive closure of entity keys and identical unencoded feature profiles."""
    cols = []
    for field in fields:
        values = np.asarray(field)
        if pd.isna(values).any():
            raise ValueError("Missing predictor")
        cols.extend(values.T if values.ndim == 2 else [values])
    profiles = pd.MultiIndex.from_arrays(cols)
    parents = np.arange(len(profiles))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for key in (*keys, profiles):
        ids, _ = pd.factorize(key)
        if len(ids) != len(parents) or (ids < 0).any():
            raise ValueError("Invalid group identifier")
        first = {}
        for i, block in enumerate(ids):
            parents[root(i)] = root(first.setdefault(block, i))
    return np.array([root(i) for i in range(len(profiles))])


def _partition(blocks):
    ids, _ = pd.factorize(blocks)
    if np.unique(ids).size < 3 or (ids < 0).any():
        raise ValueError("Invalid block count")
    rng = np.random.default_rng(SEED)
    folds = np.zeros(len(ids), dtype=np.int64)
    for k in (2, 1):
        active = folds == 0
        units, counts = np.unique(ids[active], return_counts=True)
        order = rng.permutation(len(units))
        # A connected component can exceed the target fold size on its own.
        # Skip overshoots that move away from 20%, then keep trying smaller blocks.
        target = .2*active.sum()
        picked, size = [], 0
        for i in order:
            if len(picked) == len(units)-k:
                break
            if abs(size + counts[i] - target) < abs(size - target):
                picked.append(i)
                size += counts[i]
        if not picked:
            picked.append(order[np.argmin(counts[order])])
        folds[np.isin(ids, units[picked])] = k
    return folds


def _matrix(field, train):
    values = np.asarray(field)
    if values.dtype.kind in "USO":
        levels = np.unique(values[train])
        return (values[:, None] == levels[None, :]).astype(np.float64)
    return values.astype(np.float64).reshape(len(train), -1)


def _prepare(fields, target, keys):
    folds = _partition(_blocks(fields, keys))
    matrices = [_matrix(field, folds == 0) for field in fields]
    x = np.ascontiguousarray(np.column_stack(matrices)) + 0.
    y = np.asarray(target, dtype=np.int64)
    groups = np.repeat(np.arange(len(fields), dtype=np.int64), [a.shape[1] for a in matrices])
    if not (1000 <= len(x) <= 12000 and y.shape == (len(x),) and 6 <= len(fields) <= 40
            and x.shape[1] == len(groups) <= 90 and np.isfinite(x).all() and (folds == 2).sum() >= 32):
        raise ValueError("Invalid design dimensions or entries")
    if any(not np.array_equal(np.unique(y[folds == i]), [0, 1]) for i in range(3)):
        raise ValueError("One-class split")
    if np.unique(groups[np.ptp(x[folds == 0], axis=0) > 0]).size != len(fields):
        raise ValueError("Constant raw field on inner training")
    profiles = pd.util.hash_pandas_object(pd.DataFrame(x), index=False).to_numpy()
    if sum(np.unique(profiles[folds == k]).size for k in range(3)) != np.unique(profiles).size:
        raise ValueError("Encoded profiles overlap across splits")
    return x, y, folds, groups


_BUILDERS = {fn.__name__[1:]: fn for fn in (
    _airlinks, _railchange, _melcycle, _terrace, _screenkeep, _minterms, _civicdone, _streetsite, _rackroof,
)}
TASKS = tuple(_BUILDERS)


def load(name):
    """Return x, y, test, yt, tr, val, groups. Indices address the training part."""
    if name not in _BUILDERS:
        raise ValueError(f"Unknown task {name!r}")
    x, y, folds, groups = _prepare(*_BUILDERS[name]())
    train = folds != 2
    tr, val = (np.flatnonzero(folds[train] == k).astype(np.int64) for k in (0, 1))
    return x[train], y[train], x[~train], y[~train], tr, val, groups
