"""Supplementary real observations for suite 169, without model fitting."""

from hashlib import sha256
from pathlib import Path
import tempfile
from urllib.request import urlopen

import numpy as np
import pandas as pd


CACHE = Path("outputs/suite169/extra/v1")
SOURCES = {
    "power_fixed.csv": (
        "https://raw.githubusercontent.com/wri/global-power-plant-database/7a91cfbb2a4e272597acbc00506d61fc1ec73b3d/output_database/global_power_plant_database.csv",
        "4b1f93e0fd93664f18684d9b05d0a52ed9658c6a8cf0d21ff2520791379ba7fc"),
    "planets.csv": (
        "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+pl_name,hostname,discoverymethod,disc_year,ra,dec,st_teff,st_mass,st_rad,sy_dist,sy_vmag,sy_kmag,sy_gaiamag+from+pscomppars+order+by+pl_name&format=csv",
        "7c04b7fcafcddf040339e37d00d235b841abff2c0080f5580b344bdf27537a69"),
    "seismic.csv": (
        "https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv&starttime=2022-01-01&endtime=2022-04-01&minlatitude=32&maxlatitude=42&minlongitude=-125&maxlongitude=-114&orderby=time-asc",
        "7b0ca42d3c81086b8f289de24089d4a74977fe578a56e71ce57d4a5124a5ce30"),
    "crossings.csv": (
        "https://data.transportation.gov/resource/m2f8-22s6.csv?$select=crossingid,crossingidsuffix,latitude,longitude,totaldaylightthrutrains,totalnighttimethrutrains,maximumtimetablespeed,numberofmaintracks,trafficlane,highwaypaved,annualaveragedailytrafficcount,countroadwaygatearms&$where=crossingclosed='No'%20and%20crossingtype='Public'%20and%20crossingpurpose='Highway'%20and%20crossingposition='At%20Grade'%20and%20reporttype='Major'%20and%20reportstatus='Published'%20and%20statename%20in('ILLINOIS','INDIANA','OHIO','PENNSYLVANIA','MICHIGAN','NEW%20YORK')&$order=crossingid,crossingidsuffix&$limit=100000",
        "fe18efd505ed7b2ebfd7cb18b2456a193e7ff4c1fbee616c44108a69e7aa79bb"),
    "rail.csv": (
        "https://raw.githubusercontent.com/rfordatascience/tidytuesday/16d1730d725ebda7d60573a4732284675c8b2447/data/2019/2019-02-26/full_trains.csv",
        "45b420cdf60b3afc6d88851940af02b9a5be1238ed092bf7f5595c823b91def6"),
    "climate.csv": (
        "https://raw.githubusercontent.com/rfordatascience/tidytuesday/16d1730d725ebda7d60573a4732284675c8b2447/data/2025/2025-10-21/historic_station_met.csv",
        "7e32a577482fb64d880555d207bdf021d9f1cb8d188baa17199cd9cd286d105e"),
    "stations.csv": (
        "https://raw.githubusercontent.com/rfordatascience/tidytuesday/16d1730d725ebda7d60573a4732284675c8b2447/data/2025/2025-10-21/station_meta.csv",
        "b6d2a01d875d75414ef0d47420df6f0153430d91f4b13b96f0899a7aed4451f4"),
    "ndbc20.gz": (
        "https://www.ndbc.noaa.gov/data/historical/stdmet/46042h2020.txt.gz",
        "5aaf4853a504f66c181f455ea99d38c6c5cfa4f7ad796d8ecc171708cc281122"),
    "b2021.gz": (
        "https://www.ndbc.noaa.gov/data/historical/stdmet/46042h2021.txt.gz",
        "4f5163c3df6949f18ef5880f6800922172865031c8500c170546d081af6d7021"),
    "b2022.gz": (
        "https://www.ndbc.noaa.gov/data/historical/stdmet/46042h2022.txt.gz",
        "3c23a2d7589c439bfdde380f3ca747225067159ce29c06c7bcb74d18b11cf33c"),
    "b2023.gz": (
        "https://www.ndbc.noaa.gov/data/historical/stdmet/46042h2023.txt.gz",
        "807a66353389c5acf74bdeeff2621d07ae46a190cdaa08f62f5306b8f5be63ab"),
    "gb2020.csv": (
        "https://api.neso.energy/dataset/8f2fe0af-871c-488d-8bad-960426f24601/resource/33ba6857-2a55-479f-9308-e5c4c53d4381/download/demanddata_2020.csv",
        "7121b6fbf317862febe364f6b702184836b174327bf503ac143de1191f61f141"),
    "gb2021.csv": (
        "https://api.neso.energy/dataset/8f2fe0af-871c-488d-8bad-960426f24601/resource/18c69c42-f20d-46f0-84e9-e279045befc6/download/demanddata_2021.csv",
        "b9f7285fecec48b05244c5bd3206c14d2409ab6da9cfc5c3b976104d5d5734ef"),
    "gb2022.csv": (
        "https://api.neso.energy/dataset/8f2fe0af-871c-488d-8bad-960426f24601/resource/bb44a1b5-75b1-4db2-8491-257f23385006/download/demanddata_2022.csv",
        "fc6bd5d5a8e8b9094ae748ae6f62d688797577ca3be8e66acbffdda771a5b6c4"),
    "gb2023.csv": (
        "https://api.neso.energy/dataset/8f2fe0af-871c-488d-8bad-960426f24601/resource/bf5ab335-9b40-4ea4-b93a-ab4af7bce003/download/demanddata_2023.csv",
        "cb6f7b91dd6a5defbdd918e3db440b8e6cec5855ef18a8715bb8e294b50cfa23"),
    "gb2024.csv": (
        "https://api.neso.energy/dataset/8f2fe0af-871c-488d-8bad-960426f24601/resource/f6d02c0f-957b-48cb-82ee-09003f2ba759/download/demanddata_2024.csv",
        "fa7895b6e9ab5eb1b450949d969cb18ffeb6005359fc71c79c87e1c47e59cac6"),
}


def _source(name):
    url, digest = SOURCES[name]
    path = CACHE / name
    if not path.is_file():
        CACHE.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=120) as response:
            data = response.read()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Changed upstream {name}. Restore v1 SHA-256 {digest}")
        with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as out:
            out.write(data)
        Path(out.name).replace(path)
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Invalid v1 SHA-256 for {name}")
    return path


def _partition(keys):
    """Treat blocks as indivisible, keeping close to 20 percent by row count."""
    blocks = np.asarray(keys)
    rng = np.random.default_rng(169011)

    def holdout(current):
        _, ix, counts = np.unique(current, axis=0, return_inverse=True, return_counts=True)
        order = rng.permutation(len(counts))
        cutoff = 1 + np.argmin(np.abs(5 * counts[order].cumsum()[:-1] - len(current)))
        return np.isin(ix.reshape(-1), order[:cutoff])

    test = holdout(blocks)
    folds = 2 * test.astype(np.int64)
    folds[~test] = holdout(blocks[~test])
    return folds


def _spatial(df, label, fields, coords, multiplier):
    grid = np.floor(df[coords].to_numpy(dtype=np.float64) * multiplier).astype(np.int64)
    return df[fields], label, _partition(grid), None


def _solarplant():
    fields = ["latitude", "longitude", "capacity_mw", "commissioning_year"]
    df = pd.read_csv(_source("power_fixed.csv"), usecols=fields+["primary_fuel", "gppd_idnr"]).dropna()
    if not df.gppd_idnr.is_unique:
        raise ValueError("Duplicate power station")
    df = df.loc[(df.capacity_mw > 0) & ~df.duplicated(fields[:2], keep=False)]
    return _spatial(df, df.primary_fuel == "Solar", fields, fields[:2], 0.5)


def _exotransit():
    fields = ["st_teff", "st_mass", "st_rad", "sy_dist", "sy_vmag"]
    df = pd.read_csv(_source("planets.csv"))
    df = df.loc[df.disc_year <= 2025].dropna(subset=fields+["discoverymethod", "hostname", "ra", "dec"])
    if (not df.pl_name.is_unique or df.groupby(["ra", "dec"]).hostname.nunique().max() > 1
            or df.groupby("hostname")[["ra", "dec"]].nunique().max().max() > 1):
        raise ValueError("Ambiguous host")
    return df[fields], df.discoverymethod == "Transit", _partition(df.hostname.to_numpy(dtype=str)), None


def _quarry():
    df = pd.read_csv(_source("seismic.csv"))
    keep = df.type.isin(["quarry blast", "earthquake"]) & (df.status == "reviewed")
    df = df.loc[keep].dropna(subset=["latitude", "longitude", "time", "mag"]).copy()
    when = pd.to_datetime(df.time, utc=True)
    if not df.id.is_unique or not (when < pd.Timestamp("2022-04-01", tz="UTC")).all():
        raise ValueError("Unexpected event key or date")
    df["hour"] = when.dt.hour
    df["weekday"] = when.dt.day_of_week
    fields = ["latitude", "longitude", "mag", "hour", "weekday"]
    x, y, folds, _ = _spatial(df, df.type == "quarry blast", fields, fields[:2], 4)
    return x, y, folds, [0, 1, 2, 3, 3]


def _railgate():
    df = pd.read_csv(_source("crossings.csv")).dropna()
    if not df.crossingid.is_unique or not df.highwaypaved.isin(["Yes", "No"]).all():
        raise ValueError("Unexpected FRA record")
    df["paved"] = (df.highwaypaved == "Yes").astype(int)
    fields = ["latitude", "longitude", "totaldaylightthrutrains", "totalnighttimethrutrains",
              "maximumtimetablespeed", "numberofmaintracks", "trafficlane", "paved",
              "annualaveragedailytrafficcount"]
    df = df.loc[(df.trafficlane > 0) & (df.annualaveragedailytrafficcount > 0)
                & (df.countroadwaygatearms >= 0) & ~df.duplicated(fields[:2], keep=False)]
    return _spatial(df, df.countroadwaygatearms > 0, fields, fields[:2], 2)


def _ukfrost():
    weather = pd.read_csv(_source("climate.csv"))
    sites = pd.read_csv(_source("stations.csv"))
    df = weather.merge(sites, on="station", how="left", validate="many_to_one")
    if df.duplicated(["year", "month", "station"]).any() or df.lat.isna().any():
        raise ValueError("UK station key")
    df = df.loc[df.year.between(1950, 2024) & df.af.between(0, 31)]
    return df[["year", "month", "lat", "lng"]], df.af > 0, _partition(df.station.to_numpy(dtype=str)), None


def _sncfcancel():
    df = pd.read_csv(_source("rail.csv"))
    route = ["departure_station", "arrival_station"]
    df["period"] = 12 * df.year + df.month
    df = df.sort_values("period", kind="stable")
    if df.duplicated(route+["period"]).any():
        raise ValueError("Duplicate route-month")
    fields = ["journey_time_avg", "total_num_trips", "num_late_at_departure",
              "num_arriving_late", "num_of_canceled_trains"]
    by_route = df.groupby(route)
    lag = by_route[fields].shift(1)
    # Forecast periods from May 2017 and February 2018. Omit the previous
    # targets so that an individual source month is never used in two folds.
    first_val, first_test = 2017*12+5, 2018*12+2
    keep = ((by_route.period.diff() == 1) & lag.notna().all(axis=1)
            & ~df.period.isin([first_val-1, first_test-1]) & df.num_of_canceled_trains.notna())
    x = pd.concat([df[["year", "month"]], lag], axis=1).loc[keep]
    folds = np.searchsorted([first_val, first_test], df.period[keep], side="right")
    return x, df.num_of_canceled_trains[keep] > 0, folds, None


def _roughsea():
    data = [pd.read_csv(_source(f), sep=r"\s+", skiprows=[1])
            for f in ("ndbc20.gz", "b2021.gz", "b2022.gz", "b2023.gz")]
    df = pd.concat(data, ignore_index=True)
    df = df.loc[df.mm == 40].copy()
    df.index = pd.to_datetime(dict(year=df["#YY"], month=df.MM, day=df.DD, hour=df.hh, minute=df.mm))
    df = df.sort_index()
    fields = ["#YY", "MM", "DD", "hh", "WDIR", "WSPD", "GST", "PRES", "ATMP", "WTMP"]
    # Exact six-hour lookup within each calendar year. Leave the first
    # complete day of each later year out of the corresponding holdout.
    when = df.index + pd.Timedelta(hours=6)
    target = df.WVHT.reindex(when).to_numpy()
    valid = (df.WDIR.between(0, 360) & (df.WSPD < 99) & (df.GST < 99) & (df.PRES < 9999)
             & (df.ATMP < 999) & (df.WTMP < 999) & (target >= 0) & (target < 99)
             & (df.index.year == when.year) & ((df.index.year < 2022) | (df.index.day_of_year > 1)))
    folds = np.searchsorted([2022, 2023], df.index.year[valid], side="right")
    return df.loc[valid, fields], target[valid] >= 2.5, folds, None


def _ifaflow():
    pieces = []
    months = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()
    lagged = ["ND", "EMBEDDED_WIND_GENERATION", "EMBEDDED_SOLAR_GENERATION", "IFA_FLOW"]
    for year in range(2020, 2025):
        d = pd.read_csv(_source(f"gb{year}.csv"))
        raw = d.SETTLEMENT_DATE.str.upper().str.split("-", expand=True)
        if not (raw[2].astype(int) % 100 == year % 100).all():
            raise ValueError("Unexpected settlement date")
        month = raw[1].map({m: i+1 for i, m in enumerate(months)})
        date = pd.to_datetime(dict(year=year, month=month, day=raw[0].astype(int)))
        d["date"] = date
        if d.duplicated(["date", "SETTLEMENT_PERIOD"]).any():
            raise ValueError("Duplicate settlement period")
        # Remove short/long local settlement days before joining, separately per year.
        d = d.loc[d.groupby("date").date.transform("size") == 48].copy()
        keys = ["date", "SETTLEMENT_PERIOD"]
        past = d[keys+lagged].copy()
        past.date += pd.Timedelta(days=1)
        frame = d[keys+["IFA_FLOW"]].rename(columns={"IFA_FLOW": "outcome"})
        frame = frame.merge(past, on=keys, validate="one_to_one").dropna()
        frame["year"] = year
        frame["doy"] = frame.date.dt.day_of_year
        frame["weekday"] = frame.date.dt.day_of_week
        pieces.append(frame)
    df = pd.concat(pieces, ignore_index=True).sort_values(["date", "SETTLEMENT_PERIOD"])
    x = df[["year", "doy", "weekday", "SETTLEMENT_PERIOD"]+lagged]
    folds = np.searchsorted([2023, 2024], df.year, side="right")
    return x, df.outcome > 0, folds, [0, 0, 0, 1, 2, 3, 4, 5]


def _prepare(features, labels, folds, groups):
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    folds = np.asarray(folds)
    groups = np.asarray(groups if groups is not None else np.arange(x.shape[1]), dtype=np.int64)
    if (not 5000 <= len(x) <= 100000 or len(x) != len(y) or len(x) != len(folds)
            or not np.isfinite(x).all() or x.shape[1] > 64 or len(groups) != x.shape[1]
            or not 4 <= len(np.unique(groups)) <= 32
            or not np.array_equal(np.unique(groups), np.arange(groups.max()+1))
            or not np.array_equal(np.unique(folds), [0, 1, 2])
            or any(not np.array_equal(np.unique(y[folds == k]), [0, 1]) for k in range(3))):
        raise ValueError("Invalid 169 task")
    profile = pd.util.hash_pandas_object(pd.DataFrame(x + 0.), index=False).to_numpy()
    if sum(len(np.unique(profile[folds == k])) for k in range(3)) != len(np.unique(profile)):
        raise ValueError("Encoded profiles cross folds")
    train = folds != 2
    tr, val = (np.flatnonzero(folds[train] == k).astype(np.int64) for k in (0, 1))
    return x[train], y[train], x[~train], y[~train], tr, val, groups


_BUILDERS = {
    "solarplant": _solarplant, "exotransit": _exotransit, "quarry": _quarry,
    "railgate": _railgate, "ukfrost": _ukfrost, "sncfcancel": _sncfcancel,
    "roughsea": _roughsea, "ifaflow": _ifaflow,
}
TASKS = tuple(_BUILDERS)


def load(name):
    """Return x, y, test, yt, tr, val, groups with zero-based indices."""
    if name not in TASKS:
        raise ValueError(f"Unknown task {name!r}")
    return _prepare(*_BUILDERS[name]())
