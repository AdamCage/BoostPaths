"""Seven public collections for study 249. Only --fetch may contact the network."""
import argparse
from hashlib import file_digest
from numbers import Integral
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
import shutil

import numpy as np
import pandas as pd


CACHE = Path(__file__).resolve().parents[2] / "outputs/shared249/bench"
SEED = 249011
_R = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/"
_T = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/16d1730d725ebda7d60573a4732284675c8b2447/data/"
SOURCES = {
    "chartup": (_T+"2021/2021-09-14/billboard.csv", "4be671b1b0d3b194867b776e8250bdc82c180ba321b05e240a84efdcf47f8782"),
    "windmake": (_T+"2020/2020-10-27/wind-turbine.csv", "b912dd4033b47f6c92022a8b480971a448f6466cd602ba62d2ca7e72305829b7"),
    "forecastus": (_T+"2022/2022-12-20/weather_forecasts.csv", "2d26f95ce4084e5c62e2159600b1fef083f4c6cd483c6f413f779551dd92d48e"),
    "cities": (_T+"2022/2022-12-20/cities.csv", "59d5f7338c7d257fe3a2ad489ab7e9512a859dcb5030f127d204b4e9d3d7b443"),
    "cycleway": (_T+"2019/2019-04-02/bike_traffic.csv", "906da2917c0a8385287ad3082bff72e069ec240d7215cb2b93e8f8d606773760"),
    "fuelcut": (_T+"2024/2024-05-21/emissions.csv", "5a4c725736453ef59cf227c86012fda71232015c3ea1970df8beb8cf1c45a232"),
    "tranlake": (_T+"2025/2025-09-30/cranes.csv", "f5280364f3cab9304e6f5f7e0474fb0d8700b88019e04fcc0f02085174d2215e"),
    "ansett": (_R+"tsibbledata/ansett.csv", "249e287d8c3dee60ddba4298ba033aea86c5d025fca2fdd59f43dab58f8522ec"),
}
TASKS = tuple(k for k in SOURCES if k != "cities")


def _check(task, path):
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing. Run python -m research.shared249.bench --fetch")
    with path.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != SOURCES[task][1]:
            raise ValueError(f"{task} SHA-256 mismatch")
    return path


def _path(task):
    return CACHE / SOURCES[task][0].split("/")[-1]


def fetch():
    CACHE.mkdir(parents=True, exist_ok=True)
    for task, (url, _) in SOURCES.items():
        dest = _path(task)
        if not dest.exists():
            with NamedTemporaryFile(dir=CACHE, delete=False) as handle:
                tmp = Path(handle.name)
            try:
                with urlopen(url, timeout=180) as response, tmp.open("wb") as stream:
                    shutil.copyfileobj(response, stream)
                _check(task, tmp)
                try:
                    dest.hardlink_to(tmp)
                except FileExistsError:
                    pass
            finally:
                tmp.unlink(missing_ok=True)
        _check(task, dest)


def _read(task, **kwargs):
    return pd.read_csv(_check(task, _path(task)), **kwargs)


def _phase(time, j, starts, test):
    return np.searchsorted([starts[j], test], time, side="right").astype(np.int64)


def _lag(d, keys, time, x, lags, phase, step=1):
    """Use only consecutive past observations of this series within this role."""
    g = d.groupby([*(d[k] for k in keys), phase.copy()], sort=False)
    if d.duplicated([*keys, time]).any() or not g[time].diff().dropna().gt(0).all():
        raise ValueError("Invalid ordering")
    past = [g[x].shift(k).to_numpy() for k in lags]
    keep = (d[time]-g[time].shift(max(lags))).eq(max(lags)*step)
    phase[~keep.to_numpy() | ~np.isfinite(np.column_stack(past)).all(axis=1)] = -1
    return np.column_stack(past)


_FUELS = ("Oil & NGL", "Natural Gas", "Bituminous Coal", "Metallurgical Coal", "Lignite Coal",
          "Sub-Bituminous Coal", "Thermal Coal", "Anthracite Coal", "Cement")
_ROUTES = ("ADL-PER", "MEL-ADL", "MEL-BNE", "MEL-OOL", "MEL-PER",
           "MEL-SYD", "SYD-ADL", "SYD-BNE", "SYD-OOL", "SYD-PER")
FIELD_GROUPS = {
    "forecastus": (*range(11), 11, 11, 11, 11, 11),
    "fuelcut": (*range(9), *([9]*len(_FUELS))),
    "ansett": (*range(10), 10, 10, 10, *([11]*len(_ROUTES))),
}


def _chartup(j):
    d = _read("chartup", usecols=["week_id", "week_position", "song_id"])
    d["date"] = pd.to_datetime(d.week_id, format="%m/%d/%Y")
    d = d.loc[d.date.dt.year >= 1996].sort_values(["date", "week_position"])
    weeks = d.date.drop_duplicates()
    if (not weeks.diff().dropna().eq(pd.Timedelta(weeks=1)).all()
            or not d.groupby("date").week_position.nunique().eq(100).all()
            or d.duplicated(["date", "song_id"]).any()):
        raise ValueError("Invalid weekly chart")
    d["week"] = (d.date-weeks.min()).dt.days//7
    phase = _phase(d.date.dt.year, j, (2013, 2012, 2011), 2016)
    rank = d.set_index(["week", "song_id"]).week_position

    def at(offset):
        index = pd.MultiIndex.from_arrays([d.week+offset, d.song_id])
        return rank.reindex(index, fill_value=101).to_numpy()

    # Exclude all windows crossing a boundary. No full-lifetime statistics.
    by = d.week.groupby(phase)
    ok = d.week.ge(by.transform("min")+4) & d.week.lt(by.transform("max"))
    phase[~ok.to_numpy()] = -1
    x = np.column_stack((d.date.dt.year, d.date.dt.month, d.date.dt.day,
                         d.week_position, *(at(-t) for t in range(1, 5))))
    return x, at(1) < d.week_position.to_numpy(), phase


def _sites(d):
    """Keep projects and spatial neighbours within 10 km in the same component."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    labels, projects = pd.factorize(d.project_name, sort=True)
    lat, lon = np.deg2rad(d[["latitude", "longitude"]].to_numpy().T)
    xyz = np.column_stack((np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)))
    links = cKDTree(xyz).query_pairs(2*np.sin(5/6371), output_type="ndarray")
    src, dst = labels[links].T
    graph = coo_matrix((np.ones(len(src)), (src, dst)), shape=(len(projects),)*2)
    return connected_components(graph, directed=False)[1][labels]


def _windmake(j):
    d = _read("windmake").dropna(subset=["project_name", "turbine_rated_capacity_k_w"])
    d = d.loc[~d.duplicated(["latitude", "longitude"], keep=False)]
    site = _sites(d)
    groups = np.random.default_rng(SEED).permutation(np.unique(site))
    test, rest = np.split(groups, [len(groups)//5])
    val = np.random.default_rng(SEED+1+j).permutation(rest)[:len(rest)//5]
    phase = np.select([np.isin(site, test), np.isin(site, val)], [2, 1], default=0)
    x = np.column_stack((d.latitude, d.longitude, d.commissioning_date.str[:4].astype(int),
                         d.turbine_rated_capacity_k_w, d.rotor_diameter_m, d.hub_height_m,
                         d.total_project_capacity_mw))
    return x, d.manufacturer.eq("Vestas").to_numpy(), phase.astype(np.int64)


def _forecastus(j):
    d = _read("forecastus")
    keys = ["city", "state", "date"]
    d = d.loc[d.high_or_low.eq("high") & d.forecast_hours_before.isin([24, 36, 48])]
    old = d.pivot(index=keys, columns="forecast_hours_before", values="forecast_temp")
    d = d.loc[d.forecast_hours_before.eq(24)]
    d = d.merge(old[[36, 48]], on=keys, validate="one_to_one")
    d = d.merge(_read("cities"), on=["city", "state"], how="left", validate="many_to_one")
    d = d.loc[d.possible_error.eq("none")].dropna(
        subset=["observed_temp", "forecast_temp", 36, 48, "forecast_outlook"])
    d = d.sort_values(["date", "city", "state"])
    date, outlook = pd.to_datetime(d.date), d.forecast_outlook
    phase = _phase(d.date, j, ("2021-12-01", "2021-11-01", "2021-10-01"), "2022-03-01")
    # The forecast origin should be strictly after the previous part.
    phase[(date-date.groupby(phase).transform("min")).dt.days.to_numpy() < 3] = -1
    x = np.column_stack((date.dt.year, date.dt.month, date.dt.day,
                         d.lon, d.lat, d.elevation, d.distance_to_coast, d.elevation_change_four,
                         d.forecast_temp, d[36], d[48], outlook.eq("SUNNY"), outlook.eq("PTCLDY"),
                         outlook.isin(["MOCLDY", "CLOUDY"]), outlook.isin(["RAIN", "SHWRS", "TSTRMS"]),
                         outlook.isin(["SNOW", "SNOSHW", "RNSNOW", "BLZZRD", "SLEET"])))
    return x, d.observed_temp.gt(d.forecast_temp).to_numpy(), phase


def _cycleway(j):
    d = _read("cycleway")
    d = d.loc[d.crossing.eq("Broadway Cycle Track North Of E Union St")]
    d["hour"] = pd.to_datetime(d.date, format="%m/%d/%Y %I:%M:%S %p")
    d = d.pivot(index="hour", columns="direction", values="bike_count").reset_index()
    d = d.loc[d.hour.dt.year <= 2018].copy()
    phase = _phase(d.hour.dt.strftime("%Y-%m"), j, ("2017-04", "2017-01", "2016-10"), "2018-01")
    d["t"] = (d.hour-d.hour.min()).dt.total_seconds()/3600
    hist = _lag(d, [], "t", ["North", "South"], (1, 2, 3, 24, 48, 168), phase)
    phase[d[["North", "South"]].isna().any(axis=1).to_numpy()] = -1
    date = d.hour.dt
    x = np.column_stack((date.year, date.month, date.day, date.day_of_week, date.hour, hist))
    return x, d.North.gt(d.South).to_numpy(), phase


def _fuelcut(j):
    d = _read("fuelcut").sort_values(["year", "parent_entity", "commodity"])
    phase = _phase(d.year, j, (2008, 2006, 2004), 2015)
    hist = _lag(d, ["parent_entity", "commodity"], "year",
                ["production_value", "total_emissions_MtCO2e"], (2, 3, 4, 5), phase)
    x = np.column_stack((d.year, hist, *(d.commodity.eq(name) for name in _FUELS)))
    return x, d.total_emissions_MtCO2e.to_numpy() < hist[:, 1], phase


def _tranlake(j):
    d = _read("tranlake").dropna(subset=["observations"])
    d = d[~d.weather_disruption].drop_duplicates(["date", "observations"]).sort_values("date")
    date = pd.to_datetime(d.date)
    phase = _phase(date.dt.year, j, (2014, 2013, 2012), 2019)
    d["t"] = (date-date.min()).dt.days
    hist = _lag(d, [], "t", ["observations"], (1, 2), phase)
    x = np.column_stack((date.dt.year, date.dt.month, date.dt.day, hist))
    return x, d.observations.to_numpy() > hist[:, 0], phase


def _ansett(j):
    d = _read("ansett").sort_values(["Week", "Airports", "Class"])
    date = pd.to_datetime(d.Week+" 1", format="%G W%V %u")
    d["t"] = (date-date.min()).dt.days//7
    phase = _phase(d.Week, j, ("1991 W17", "1991 W08", "1990 W51"), "1992 W01")
    hist = _lag(d, ["Airports", "Class"], "t", ["Passengers"], tuple(range(1, 9)), phase)
    x = np.column_stack((d.Week.str[:4].astype(int), d.Week.str[-2:].astype(int), hist,
                         *(d.Class.eq(c) for c in ("Business", "Economy", "First")),
                         *(d.Airports.eq(c) for c in _ROUTES)))
    return x, d.Passengers.to_numpy() > hist[:, 0], phase


_BUILDERS = dict(zip(TASKS, (_chartup, _windmake, _forecastus, _cycleway, _fuelcut,
                             _tranlake, _ansett), strict=True))


def load(task, replication=0):
    if (task not in TASKS or isinstance(replication, bool)
            or not isinstance(replication, Integral) or replication not in (0, 1, 2)):
        raise ValueError("Expected known source and replication 0, 1 or 2")
    x, y, role = _BUILDERS[task](int(replication))
    keep = role >= 0
    x = np.ascontiguousarray(x[keep], dtype=np.float64)
    y = np.ascontiguousarray(y[keep], dtype=np.int64)
    role = role[keep]
    parts = tuple(np.flatnonzero(role == i).astype(np.int64) for i in range(3))
    if (x.ndim != 2 or x.shape[0] != len(y) or not 5 <= x.shape[1] <= 64
            or len(y) != sum(map(len, parts)) or any(len(ix) < 100 or set(y[ix]) != {0, 1} for ix in parts)):
        raise ValueError("Invalid partition or dimensions")
    for z in (x, x.astype(np.float32)):
        if not np.isfinite(z).all():
            raise ValueError("Invalid numeric features")
        z[z == 0] = 0.
        key = z.view(f"V{z.strides[0]}").ravel()
        order = np.argsort(key, kind="stable")
        if np.any((key[order[:-1]] == key[order[1:]]) & (np.diff(role[order]) != 0)):
            raise ValueError("Cross-role profile")
    return x, y, *parts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true", help="Download missing verified files")
    if p.parse_args().fetch:
        fetch()
    for task in TASKS:
        for j in range(3):
            x, y, *parts = load(task, j)
            print(task, j, x.shape, [(len(i), int(y[i].sum())) for i in parts], flush=True)


if __name__ == "__main__":
    main()
