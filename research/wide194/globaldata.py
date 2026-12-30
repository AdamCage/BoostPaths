"""International wide inputs for 194. No learners or outcome-dependent encoders."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd


SEED = 194011
CACHE = Path("outputs/wide194/globaldata")
SOURCES = {
    "ukr": (
        "https://roadtraffic.dft.gov.uk/api/raw-counts?filter%5Byear%5D=2023&filter%5Bregion_id%5D=1&page%5Bsize%5D=10000",
        "fa2fb8b133b48daae3e37f40ea58a9c1836a798a067edeeb15f353a1f70a0412"),
    "ukr2": (
        "https://roadtraffic.dft.gov.uk/api/raw-counts?filter%5Byear%5D=2023&filter%5Bregion_id%5D=1&page%5Bsize%5D=10000&page%5Bnumber%5D=2",
        "2e2565f08ef578a1b21fe8cf18efa66987b097f400f44b199bc86388cb2b9356"),
    "dkprice": (
        "https://api.energidataservice.dk/dataset/Elspotprices?start=2023-01-01&end=2025-01-01&filter=%7B%22PriceArea%22%3A%22DK1%22%7D&sort=HourUTC%20ASC&limit=20000",
        "5bbfccda1cc471d50d2e708dfca042298e5735232db733fb830ce9ded297f639"),
    "dkpower": (
        "https://api.energidataservice.dk/dataset/ProductionConsumptionSettlement?start=2023-01-01&end=2025-01-01&filter=%7B%22PriceArea%22%3A%22DK1%22%7D&sort=HourUTC%20ASC&limit=20000",
        "16743705b1f4ebdecdc1ce46a0cd2362d3309701eb7e0b2b4d8aa242e03bb971"),
    "rdwmonth": (
        "https://opendata.rdw.nl/resource/m9d7-ebf2.csv?$select=voertuigsoort,merk,handelsbenaming,datum_eerste_toelating,bruto_bpm,inrichting,aantal_zitplaatsen,aantal_cilinders,cilinderinhoud,massa_ledig_voertuig,toegestane_maximum_massa_voertuig,catalogusprijs,aantal_deuren,lengte,breedte,wielbasis&$where=voertuigsoort='Personenauto'%20AND%20datum_eerste_toelating%20BETWEEN%20'20190701'%20AND%20'20190731'&$order=kenteken&$limit=50000",
        "4dcda30806079173624f0df06e4f028b38d5063cb330c82a464d52e6ccfcd3f2"),
    "rdwcount": (
        "https://opendata.rdw.nl/resource/m9d7-ebf2.csv?$select=count(*)&$where=voertuigsoort='Personenauto'%20AND%20datum_eerste_toelating%20BETWEEN%20'20190701'%20AND%20'20190731'",
        "8b43569c139732a2df9e9d7ca06aefbb38ddab766fa7d5a02f311af62b0e2baa"),
    "eslocal.csv": (
        "https://equipements.sports.gouv.fr/api/explore/v2.1/catalog/datasets/data-es/exports/csv?select=equip_numero,inst_numero,new_code,dens_lib,equip_type_famille,equip_prop_type,equip_service_periode,equip_nature,equip_sol,equip_long,equip_larg,equip_eclair,equip_trib_nb,equip_vest_sport,equip_vest_ens,equip_douche,equip_sanit,equip_acc_libre,equip_saison,equip_x,equip_y&where=reg_code%3D%2711%27",
        "204ebde1e3f4be7298c0d957fc013b870ef23c930978d6ed672ccd317b221fc6"),
    "dpeu": (
        "https://data.ademe.fr/data-fair/api/v1/datasets/meg-83tjwtg8dyz4vv7h1dqe/lines?sort=numero_dpe&format=csv&size=10000&select=numero_dpe,date_etablissement_dpe,periode_construction,type_batiment,hauteur_sous_plafond,nombre_niveau_logement,surface_habitable_logement,classe_inertie_batiment,classe_altitude,zone_climatique,code_insee_ban,qualite_isolation_murs,qualite_isolation_plancher_bas,qualite_isolation_menuiseries,type_energie_n1",
        "510ba1cd6c54f1fd0fc7c0d2b1a0cb1f10b748cde86349cf8f655d64e2fe121f"),
    "irve.csv": (
        "https://proxy.transport.data.gouv.fr/resource/consolidation-transport-irve-statique",
        "4dae9ed63257e13242b728b17de061d8a1abca2b06236810665b02c1629afa94"),
    "eu": (
        "https://opendata.paris.fr/api/explore/v2.1/catalog/datasets/stationnement-voie-publique-emplacements/exports/csv",
        "d5ac38c06bc2a45ac3da82749251461a1dd700c9aeb18d906cc0461dd1cac2bd"),
    "VIA": (
        "https://balanca.mdic.gov.br/balanca/bd/tabelas/VIA.csv",
        "d4e22106d6341d55242b107761feeb8b989b8d088052f3cec4fbbae7d3895268"),
    "PAIS": (
        "https://balanca.mdic.gov.br/balanca/bd/tabelas/PAIS.csv",
        "da1c1aab0061173d4b5c8f51f79dd9c1083259b1a9ab17b818127d6be3eda07d"),
    "PAIS_BLOCO": (
        "https://balanca.mdic.gov.br/balanca/bd/tabelas/PAIS_BLOCO.csv",
        "af9a50fd32c48803671047e887f9c390e0c00fb7efc870ad33bdf212f8b5310b"),
    "NCM_SH": (
        "https://balanca.mdic.gov.br/balanca/bd/tabelas/NCM_SH.csv",
        "cd1758b2917ff24fde5fd892208765ae150098cfe1c7868fd82ab8354549e116"),
    "UF": (
        "https://balanca.mdic.gov.br/balanca/bd/tabelas/UF.csv",
        "96343d4452910dd000bdaa20e1392570ef9f81d28bb6e08b9720e916e68059fb"),
    "NCM_UNIDADE": (
        "https://balanca.mdic.gov.br/balanca/bd/tabelas/NCM_UNIDADE.csv",
        "d684a44d1c1abadc5e82aa7f632dcce3ec55af7f2e313c77e4830020742267bb"),
    "EXP2019": (
        "https://balanca.mdic.gov.br/balanca/bd/comexstat-bd/ncm/EXP_2019.csv",
        "39639a8bfa52255f93524697f285cd7cb1cfaf525ac2932ef1b73ce5b2f2f0cc"),
    "EXP2023": (
        "https://balanca.mdic.gov.br/balanca/bd/comexstat-bd/ncm/EXP_2023.csv",
        "3bfaeb2751ded80c4387ad2d4964f8fb7e4529c45810777d77a48a466e9c6b36"),
}


def _verify(path, digest, name):
    h = sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            h.update(chunk)
    if h.hexdigest() != digest:
        raise ValueError(f"{name} changed. Restore the snapshot with SHA-256 {digest}")


def _source(name):
    url, digest = SOURCES[name]
    path = CACHE / name
    if path.is_file():
        _verify(path, digest, name)
        return path
    CACHE.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=CACHE, delete=False) as out:
        tmp = Path(out.name)
    try:
        try:
            request = Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows 10; Win64; x64)"})
            with urlopen(request, timeout=180) as response, tmp.open("wb") as stream:
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
        except URLError:
            # The Brazilian government server may require the native OS CA store.
            # Both clients verify TLS. The exact byte hash remains mandatory.
            subprocess.run(["curl", "--fail", "--location", "--proto", "=https",
                            "--max-time", "240", "-sS", "-o", str(tmp), url], check=True)
        _verify(tmp, digest, name)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def _categorical(s, levels):
    if not s.isin(levels).all():
        raise ValueError("Unknown nominal value")
    return np.column_stack([s.eq(level).to_numpy() for level in levels])


def _ordinal(s, levels):
    values = s.map({value: i for i, value in enumerate(levels)})
    if values.isna().any():
        raise ValueError("Unknown ordered level")
    return values


def _day(s):
    d = pd.to_datetime(s, format="%Y-%m-%d")
    return np.column_stack([d.dt.year, d.dt.month, d.dt.day, d.dt.day_of_week])


def _sample(d):
    if len(d) <= 40000:
        return d
    idx = np.random.default_rng(SEED).choice(len(d), size=30000, replace=False)
    return d.iloc[np.sort(idx)]


def _ukmajor():
    pages = [json.loads(_source(k).read_bytes()) for k in ("ukr", "ukr2")]
    d = pd.DataFrame(pages[0]["data"] + pages[1]["data"])
    if (not all(page["total"] == len(d) for page in pages) or not d.id.is_unique or
            d.duplicated(["count_point_id", "count_date", "hour", "direction_of_travel"]).any()
            or not d.year.eq(2023).all() or not d.region_id.eq(1).all()
            or not d.road_type.isin(["Major", "Minor"]).all()):
        raise ValueError("Invalid traffic count")
    vehicles = ["pedal_cycles", "two_wheeled_motor_vehicles", "cars_and_taxis", "buses_and_coaches",
                "lgvs", "hgvs_2_rigid_axle", "hgvs_3_rigid_axle", "hgvs_4_or_more_rigid_axle",
                "hgvs_3_or_4_articulated_axle", "hgvs_5_articulated_axle", "hgvs_6_articulated_axle"]
    fields = [_day(d.count_date), d.hour, _categorical(d.direction_of_travel, list("NEWS")),
              d.easting, d.northing, *(d[c] for c in vehicles)]
    tiles = pd.MultiIndex.from_arrays([d.easting // 10000, d.northing // 10000])
    return fields, d.road_type.eq("Major"), (tiles, d.count_point_id)


def _dkbelow():
    tables = []
    for key in ("dkpower", "dkprice"):
        source = json.loads(_source(key).read_bytes())
        d = pd.DataFrame(source["records"])
        stamp = pd.to_datetime(d.HourUTC)
        if (len(d) != source["total"] or not d.PriceArea.eq("DK1").all()
                or not stamp.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all()):
            raise ValueError("Invalid hourly data")
        tables.append(d)
    power, price = tables
    if not power.HourUTC.equals(price.HourUTC) or not power.HourDK.equals(price.HourDK):
        raise ValueError("Unpaired hours")
    columns = ["CentralPowerMWh", "LocalPowerMWh", "CommercialPowerMWh", "LocalPowerSelfConMWh",
               "OffshoreWindLt100MW_MWh", "OffshoreWindGe100MW_MWh", "OnshoreWindLt50kW_MWh",
               "OnshoreWindGe50kW_MWh", "HydroPowerMWh", "SolarPowerLt10kW_MWh",
               "SolarPowerGe10Lt40kW_MWh", "SolarPowerGe40kW_MWh", "SolarPowerSelfConMWh",
               "GrossConsumptionMWh", "PowerToHeatMWh"]
    # Each window consumes its first week exclusively as history.
    lag = 7 * 24
    n = len(power) - 3*lag
    outer = n - round(.2*n)
    inner = outer - round(.2*outer)
    rows = np.arange(n) + lag * (1 + (np.arange(n) >= inner) + (np.arange(n) >= outer))
    when = pd.to_datetime(price.HourDK.iloc[rows])
    calendar = np.column_stack([when.dt.year, when.dt.month, when.dt.day_of_week, when.dt.hour])
    fields = [calendar, *(power[c].iloc[rows-lag] for c in columns)]
    if price.SpotPriceEUR.isna().any():
        raise ValueError("Missing spot price")
    return fields, price.SpotPriceEUR.iloc[rows].lt(0), None


def _rdwbody():
    d = pd.read_csv(_source("rdwmonth"))
    if (len(d) != pd.read_csv(_source("rdwcount")).iloc[0, 0]
            or not d.datum_eerste_toelating.between(20190701, 20190731).all()):
        raise ValueError("Incomplete monthly RDW data")
    d = d.loc[d.inrichting.isin(["hatchback", "stationwagen"])].dropna()
    cols = ["bruto_bpm", "aantal_zitplaatsen", "aantal_cilinders", "cilinderinhoud",
            "massa_ledig_voertuig", "toegestane_maximum_massa_voertuig", "catalogusprijs",
            "aantal_deuren", "lengte", "breedte", "wielbasis"]
    names = pd.MultiIndex.from_frame(d[["merk", "handelsbenaming"]])
    return [d[c] for c in cols], d.inrichting.eq("stationwagen"), names


def _irvecard():
    cols = ["implantation_station", "id_station_itinerance", "id_pdc_itinerance",
            "nbre_pdc", "puissance_nominale", "prise_type_ef", "prise_type_2",
            "prise_type_combo_ccs", "prise_type_chademo", "prise_type_autre", "paiement_cb",
            "station_deux_roues", "raccordement", "date_mise_en_service", "consolidated_longitude",
            "consolidated_latitude", "consolidated_is_lon_lat_correct"]
    d = pd.read_csv(_source("irve.csv"), usecols=cols, low_memory=False)
    d = d.drop_duplicates("id_pdc_itinerance", keep=False).dropna()
    d = d[d.consolidated_is_lon_lat_correct & d.date_mise_en_service.between("2010-01-01", "2025-12-31")
          & d.puissance_nominale.gt(0) & d.nbre_pdc.gt(0)]
    # Retain exactly one point per station using an outcome-free order.
    d = d.sort_values("id_pdc_itinerance").drop_duplicates("id_station_itinerance")
    where = _categorical(d.implantation_station, [
        "Parking privé réservé à la clientèle", "Parking privé à usage public",
        "Parking public", "Station dédiée à la recharge rapide", "Voirie"])
    fields = [where, d.nbre_pdc, d.puissance_nominale, d.prise_type_ef, d.prise_type_2,
              d.prise_type_combo_ccs, d.prise_type_chademo, d.prise_type_autre,
              d.station_deux_roues, d.raccordement.eq("Direct"), _day(d.date_mise_en_service),
              d.consolidated_longitude, d.consolidated_latitude]
    tiles = pd.MultiIndex.from_arrays([np.floor(d.consolidated_longitude * 10),
                                      np.floor(d.consolidated_latitude * 10)])
    return fields, d.paiement_cb.astype(bool), tiles


def _sportgate():
    d = pd.read_csv(_source("eslocal.csv"), sep=";", dtype={"new_code": str})
    if not d.equip_numero.is_unique:
        raise ValueError("Duplicate sports facility")
    d = d.drop(columns=["equip_prop_type", "equip_sol"]).dropna()
    d = d.loc[d.equip_long.gt(0) & d.equip_larg.gt(0)]
    period = _ordinal(d.equip_service_periode, [
        "Avant 1945", "1945-1964", "1965-1974", "1975-1984", "1985-1994", "1995-2004", "A partir de 2005"])
    density = _categorical(d.dens_lib, [
        "Bourgs ruraux", "Ceintures urbaines", "Centres urbains intermédiaires",
        "Grands centres urbains", "Petites villes", "Rural à habitat dispersé",
        "Rural à habitat très dispersé"])
    kind = _categorical(d.equip_nature, [
        "Découvert", "Découvrable", "Extérieur couvert", "Intérieur", "Site artificiel",
        "Site naturel", "Site naturel aménagé"])
    family = _categorical(d.equip_type_famille, [
        "Aire de sports de glaces", "Bassin de natation", "Boulodrome", "Bowling",
        "Circuit/piste de sports mécaniques", "Court de tennis", "Divers équipements",
        "Divers équipements Sports de nature", "Equipement & piste de ski",
        "Equipement d'activités de forme et de santé", "Equipement d'athlétisme",
        "Equipement de cyclisme", "Equipement équestre", "Multisports/City-stades",
        "Mur et fronton", "Parcours de golf", "Parcours sportif/santé", "Pas de tir",
        "Salle de combat", "Salle multisports", "Salle non spécialisée",
        "Salle ou terrain spécialisé", "Site d'activités aquatiques et nautiques",
        "Site d'activités aériennes", "Site de modélisme", "Skatepark & vélo Freestyle",
        "Structure Artificielle d'Escalade", "Terrain de grands jeux", "Terrain extérieur de petits jeux collectifs"])
    fields = [density, family, period, kind, d.equip_long, d.equip_larg, d.equip_eclair,
              d.equip_trib_nb, d.equip_vest_sport, d.equip_vest_ens, d.equip_douche, d.equip_sanit,
              d.equip_saison, d.equip_x, d.equip_y]
    return fields, d.equip_acc_libre, (d.inst_numero, d.new_code)


def _dpeelec():
    d = pd.read_csv(_source("dpeu"), dtype={"code_insee_ban": str}).dropna()
    if not d.numero_dpe.is_unique:
        raise ValueError("Duplicate DPE record")
    d = d[d.type_batiment.isin(["maison", "appartement"]) & d.type_energie_n1.isin(["Électricité", "Gaz naturel"])
          & d.hauteur_sous_plafond.between(1.5, 6.) & d.nombre_niveau_logement.gt(0)
          & d.surface_habitable_logement.gt(0) & d.periode_construction.ne("après 2021")
          & d.classe_altitude.ne("Non affecté") & d.zone_climatique.ne("Non affecté")]
    period = _ordinal(d.periode_construction, [
        "avant 1948", "1948-1974", "1975-1977", "1978-1982", "1983-1988", "1989-2000",
        "2001-2005", "2006-2012", "2013-2021"])
    inertia = _ordinal(d.classe_inertie_batiment, ["Légère", "Moyenne", "Lourde", "Très lourde"])
    altitude = _ordinal(d.classe_altitude, ["inférieur à 400m", "400-800m", "supérieur à 800m"])
    climate = _categorical(d.zone_climatique, ["H1a", "H1b", "H1c", "H2a", "H2b", "H2c", "H2d", "H3"])
    insulation = ["insuffisante", "moyenne", "bonne", "très bonne"]
    fields = [period, d.type_batiment.eq("maison"), d.hauteur_sous_plafond, d.nombre_niveau_logement,
              d.surface_habitable_logement, inertia, altitude, climate,
              _ordinal(d.qualite_isolation_murs, insulation),
              _ordinal(d["qualite_isolation_plancher bas"], insulation),
              _ordinal(d.qualite_isolation_menuiseries, insulation)]
    return fields, d.type_energie_n1.eq("Électricité"), d.code_insee_ban


def _curbcheck():
    cols = ["regpri", "typsta", "arrond", "plarel", "locsta", "typevoie", "parite", "lon", "lar",
            "geo_point_2d", "c_voie_vp", "datereleve", "confsign"]
    d = pd.read_csv(_source("eu"), sep=";", usecols=cols, dtype={"c_voie_vp": str}).dropna()
    d = _sample(d[d.arrond.between(1, 20) & d.datereleve.between("2020-01-01", "2025-12-31")])
    if not d.geo_point_2d.is_unique or not d.confsign.isin(
            ["Conforme", "SV Non-conforme", "SH Non-conforme", "Non conforme"]).all():
        raise ValueError("Invalid parking segment")
    rule = _categorical(d.regpri, ["2 ROUES", "AUTOCAR", "AUTRE REGIME", "ELECTRIQUE", "GIG/GIC",
                                  "GRATUIT", "LIVRAISON", "LOCATION", "PAYANT MIXTE", "PAYANT ROTATIF"])
    pattern = _categorical(d.typsta, ["Bataille", "Epi", "Longitudinal"])
    location = _categorical(d.locsta, ["Autre", "Chaussée", "Contre allée", "Contre terre plein",
                                      "Demi lincoln", "Faux lincoln", "Lincoln", "Place",
                                      "Terre plein", "Trottoir"])
    types = ["RUE", "AV", "BD", "PL", "RTE", "QU", "ALL", "PAS"]
    road = d.typevoie.str.split().str[0]
    geo = d.geo_point_2d.str.split(",", expand=True).astype(float).to_numpy()
    fields = [rule, pattern, _categorical(d.arrond, range(1, 21)), d.plarel, location,
              _categorical(road.where(road.isin(types), "other"), types + ["other"]),
              _categorical(d.parite.str.lower(), ["impair", "pair", "inconnu"]),
              d.lon, d.lar, geo, _day(d.datereleve)]
    return fields, d.confsign.eq("Conforme"), d.c_voie_vp


def _trade_rows(states, countries, sections, units):
    # Uniform subsampling without replacement by independent random ranks.
    # A running reservoir avoids storing either full annual table in memory.
    rng = np.random.default_rng(SEED)
    sample = None
    for name in ("EXP2019", "EXP2023"):
        for d in pd.read_csv(_source(name), sep=";", chunksize=100000):
            keep = (d.CO_VIA.isin([1, 4]) & d.SG_UF_NCM.isin(states)
                    & d.CO_PAIS.isin(countries) & (d.CO_NCM // 1000000).isin(sections)
                    & d.CO_UNID.isin(units) & d.VL_FOB.gt(0) & d.KG_LIQUIDO.gt(0)
                    & d.QT_ESTAT.gt(0))
            chunk = d.loc[keep].copy()
            chunk["rank"] = rng.random(len(chunk))
            both = chunk if sample is None else pd.concat([sample, chunk], ignore_index=True)
            sample = both.nsmallest(30000, "rank")
    if len(sample) != 30000 or sample.duplicated(list(sample.columns[:8])).any():
        raise ValueError("Invalid trade sample")
    return sample.reset_index(drop=True)


def _brair():
    def lookup(key):
        return pd.read_csv(_source(key), sep=";", encoding="latin-1")

    transport = lookup("VIA").set_index("CO_VIA").NO_VIA
    if transport[1] != "MARITIMA" or transport[4] != "AEREA":
        raise ValueError("Unexpected customs codes")
    area = lookup("UF")
    states = sorted(area.loc[area.CO_UF < 90, "SG_UF"])
    units = sorted(lookup("NCM_UNIDADE").CO_UNID)
    hs = lookup("NCM_SH")[["CO_SH2", "CO_NCM_SECROM"]].drop_duplicates()
    sections = hs.set_index("CO_SH2").CO_NCM_SECROM
    country = lookup("PAIS")
    exclude = country.loc[country.CO_PAIS_ISOA3.isin(["USA", "CAN", "PRI", "GUM", "ASM", "VIR", "MNP"]), "CO_PAIS"]
    regions = [39, 41, 48, 51, 61, 105, 107, 112]
    blocks = lookup("PAIS_BLOCO")
    blocks = blocks[blocks.CO_BLOCO.isin(regions) & ~blocks.CO_PAIS.isin(exclude)]
    regions_by_code = blocks.set_index("CO_PAIS").CO_BLOCO
    if not sections.index.is_unique or not regions_by_code.index.is_unique:
        raise ValueError("Ambiguous trade classifications")
    d = _trade_rows(states, regions_by_code.index, sections.index, units)
    product = (d.CO_NCM // 1000000).map(sections)
    region = d.CO_PAIS.map(regions_by_code)
    fields = [d.CO_ANO, d.CO_MES, _categorical(product, sorted(sections.unique())),
              _categorical(d.CO_UNID, units), _categorical(region, regions),
              _categorical(d.SG_UF_NCM, states), d.QT_ESTAT, d.KG_LIQUIDO, d.VL_FOB]
    return fields, d.CO_VIA.eq(4), d.CO_NCM // 10000


def _partition(keys):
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
    """Union of repeated-entity and identical-profile constraints."""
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


def _prepare(fields, target, keys):
    x = np.ascontiguousarray(np.column_stack(fields), dtype=np.float64) + 0.0
    y = np.asarray(target, dtype=np.int64)
    groups = np.repeat(np.arange(len(fields), dtype=np.int64),
                       [np.asarray(c).shape[1] if np.ndim(c) == 2 else 1 for c in fields])
    if not (1800 <= len(x) <= 40000 and len(x) == len(y) and 8 <= len(fields) <= 32
            and x.shape[1] == len(groups) <= 96 and np.isfinite(x).all()):
        raise ValueError("Invalid design dimensions or entries")
    if keys is None:
        outer = len(x) - round(.2*len(x))
        inner = outer - round(.2*outer)
        folds = np.searchsorted([inner, outer], np.arange(len(x)), side="right")
    else:
        folds = _partition(_components(keys, x))
    profiles = pd.util.hash_pandas_object(pd.DataFrame(x), index=False).to_numpy()
    if sum(np.unique(profiles[folds == k]).size for k in range(3)) != np.unique(profiles).size:
        raise ValueError("Profile crosses folds")
    if any(not np.array_equal(np.unique(y[folds == k]), [0, 1]) for k in range(3)):
        raise ValueError("One-class split")
    varied = np.ptp(x[folds == 0], axis=0) > 0
    if np.unique(groups[varied]).size != len(fields):
        raise ValueError("Constant raw field on inner training")
    return x, y, folds, groups


_BUILDERS = {
    "ukmajor": _ukmajor, "dkbelow": _dkbelow, "rdwbody": _rdwbody, "brair": _brair,
    "irvecard": _irvecard, "sportgate": _sportgate, "dpeelec": _dpeelec, "curbcheck": _curbcheck,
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
