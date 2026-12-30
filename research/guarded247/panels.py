"""Eight independent collections. Only --fetch accesses the network."""
import argparse
from hashlib import sha256
from numbers import Integral
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import pandas as pd


CACHE = Path(__file__).resolve().parents[2] / "outputs/guarded247/panels"
SEED = 247011
TASKS = ("bundes", "birdwatch", "pwtfall", "esflow", "beantrade", "biketime", "rain5city", "ricefarm")
_RD = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/"
SOURCES = {
    "Bundesliga.csv": (_RD+"vcd/Bundesliga.csv", "aa8eb38bf5ba3e1e3dac62bc9954575e8ec543d9fdf33d7ff6ab470747add1de"),
    "bird_counts.csv": (_RD+"bayesrules/bird_counts.csv", "362314123333355b957d420898c34c72f8c6d8de4d2a221867f1a9796882edc3"),
    "SumHes.csv": (_RD+"plm/SumHes.csv", "c4196e8083d474bad9c63fa4ee285db1aa23e1dc848d2d88b049dbb63beba3ab"),
    "Snmesp.csv": (_RD+"plm/Snmesp.csv", "84589aa8ca58662c191a1b105b648f7208d36b4d9a144e9aed2c38c3304050e3"),
    "coffee_imports.csv": (_RD+"stevedata/coffee_imports.csv", "9ba66b47f8c6901d77c41fec3da1462696758d93a219b85cd11c78c85afc2a1d"),
    "nyc_bikes.csv": (_RD+"tsibbledata/nyc_bikes.csv", "62e13671b30d93fdcbfd55b485e54e64352e731e0639d045796aad8658d238bc"),
    "Weather.csv": (_RD+"mosaicData/Weather.csv", "c1a43828e6a509e93e3c5a9387c3f4ec6c65e130c736deb143225d618c1ab0ea"),
    "RiceFarms.csv": (_RD+"plm/RiceFarms.csv", "c5b33303b1214ac3e42094c6d0266d44f0761be5627366252b64ee32876be829"),
}
_FILES = dict(zip(TASKS, SOURCES, strict=True))
_TEAM = ("played", "rest_days", "goals5", "against5", "wins5", "draws5")
_CLIMATE = (*(p+"_"+c for c in ("temp", "dewpt", "humidity", "hg", "vis")
              for p in ("high", "avg", "low")), "high_wind", "avg_wind", "rain")
_FARM = ("size", "seed", "urea", "pesticide", "hiredlabor", "famlabor", "wage")
FIELDS = {
    "bundes": ("season", "round", "month", *(s+c for s in ("home_", "away_") for c in _TEAM)),
    "birdwatch": ("year", *(f"{v}_lag{j}" for j in range(1, 5) for v in ("count", "hours"))),
    "pwtfall": ("year", *(f"{v}_lag{j}" for j in (1, 2) for v in ("gdp", "pop", "sr"))),
    "esflow": ("year", *(c+"_lag1" for c in ("n", "w", "y", "i", "k", "f"))),
    "beantrade": ("year", "imports_lag1", "imports_lag2", "imports_lag3"),
    "biketime": ("month", "day", "weekday", "hour", "minute", "start_lat", "start_long"),
    "rain5city": ("year", "month", "day", *(c+"_lag1" for c in _CLIMATE)),
    "ricefarm": _FARM,
}


def _check_file(name, path):
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing. Run python -m research.guarded247.panels --fetch")
    if sha256(path.read_bytes()).hexdigest() != SOURCES[name][1]:
        raise ValueError(f"{name} SHA-256 mismatch")
    return path


def fetch():
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, (url, _) in SOURCES.items():
        dest = CACHE / name
        if not dest.exists():
            with NamedTemporaryFile(dir=CACHE, delete=False) as buf:
                tmp = Path(buf.name)
            try:
                with urlopen(url, timeout=90) as stream:
                    tmp.write_bytes(stream.read())
                _check_file(name, tmp)
                try:
                    dest.hardlink_to(tmp)
                except FileExistsError:
                    pass
            finally:
                tmp.unlink(missing_ok=True)
        _check_file(name, dest)


def _read(task, **kwargs):
    name = _FILES[task]
    return pd.read_csv(_check_file(name, CACHE/name), **kwargs)


def _phase(values, validation, test):
    return np.searchsorted([validation, test], values, side="right").astype(np.int64)


def _bundes(r):
    d = _read("bundes")
    # One double-booked day, one match outside its season, two unknown dates.
    d = d.loc[~d.Year.isin([1963, 1986, 1998])].copy()
    d["date"] = pd.to_datetime(d.Date, utc=True).dt.normalize()
    d = d.sort_values(["date", "rownames"]).reset_index(drop=True)
    if not (d.date.dt.year - (d.date.dt.month < 7).astype(int)).eq(d.Year).all():
        raise ValueError("Invalid season")
    sides = []
    for side, other in [("Home", "Away"), ("Away", "Home")]:
        sides.append(pd.DataFrame(dict(year=d.Year, date=d.date, side=side, game=d.index,
                                       team=d[side+"Team"], scored=d[side+"Goals"],
                                       conceded=d[other+"Goals"])))
    games = pd.concat(sides, ignore_index=True).sort_values(["team", "year", "date"])
    if games.duplicated(["team", "date"]).any():
        raise ValueError("Ambiguous order for a club")
    games["won"] = (games.scored > games.conceded).astype(int)
    games["drawn"] = (games.scored == games.conceded).astype(int)
    clubs = games.groupby(["team", "year"], sort=False)
    games["played"] = clubs.cumcount()
    games["rest_days"] = clubs.date.diff().dt.days - 1
    for src, dst in zip(("scored", "conceded", "won", "drawn"), _TEAM[2:], strict=True):
        games[dst] = sum(clubs[src].shift(i) for i in range(1, 6))
    home, away = [games.loc[games.side == s].sort_values("game") for s in ("Home", "Away")]
    x = np.column_stack((d.Year, d.Round, d.date.dt.month, home[list(_TEAM)], away[list(_TEAM)]))
    phase = _phase(d.Year, (1994, 1992, 1990)[r], 2000)
    phase[(x[:, 3] < 5) | (x[:, 9] < 5)] = -1
    return x, (d.HomeGoals > d.AwayGoals).to_numpy(), phase


def _annual(d, key, fields, lags, phase):
    """Keep only complete consecutive backward windows in a single role."""
    if d.duplicated([key, "year"]).any():
        raise ValueError("Duplicate entity-year")
    series = d.groupby([d[key], phase], sort=False)
    x = np.column_stack([d.year, *(series[fields].shift(j) for j in range(1, lags+1))])
    phase[~d.year.sub(series.year.shift(lags)).eq(lags).to_numpy()] = -1
    return x


def _birdwatch(r):
    d = _read("birdwatch")
    # Reserve 1921–1949 solely for establishing the species list.
    known = d.loc[(d.year < 1950) & (d["count"] > 0), "species"].unique()
    d = d.loc[(d.year >= 1950) & d.species.isin(known)].sort_values(["year", "species"])
    if len(known) != 122 or len(d) != 68*122 or not d.hours.gt(0.).all():
        raise ValueError("Unexpected count history")
    phase = _phase(d.year, (1996, 1993, 1990)[r], 2005)
    x = _annual(d, "species", ["count", "hours"], 4, phase)
    return x, d["count"].gt(0).to_numpy(), phase


def _pwtfall(r):
    d = _read("pwtfall").sort_values(["year", "country"])
    phase = _phase(d.year, (1977, 1976, 1975)[r], 1981)
    x = _annual(d, "country", ["gdp", "pop", "sr"], 2, phase)
    return x, d.gdp.to_numpy() < x[:, 1], phase


def _esflow(r):
    d = _read("esflow").sort_values(["year", "firm"])
    firms = np.sort(d.firm.unique())
    if len(firms) != 738 or len(d) != 8*len(firms):
        raise ValueError("Unexpected firms")
    order = np.random.Generator(np.random.PCG64(SEED)).permutation(firms)
    valid = np.random.Generator(np.random.PCG64(SEED+1+r)).permutation(order[148:])[:118]
    phase = np.select([d.firm.isin(valid), d.firm.isin(order[:148])], [1, 2], default=0).astype(np.int64)
    x = _annual(d, "firm", ["n", "w", "y", "i", "k", "f"], 1, phase)
    return x, d.f.lt(0.).to_numpy(), phase


def _beantrade(r):
    d = _read("beantrade").sort_values(["year", "country"])
    d = d.loc[~d.country.isin(["USSR", "Yugoslavia SFR", "Netherlands Antilles (former)"])]
    phase = _phase(d.year, (2008, 2007, 2006)[r], 2014)
    x = _annual(d, "country", ["value"], 3, phase)
    # Require activity on the three previous reports, never on the response.
    phase[~(x[:, 1:] > 0.).all(axis=1)] = -1
    return x, d.value.to_numpy() > x[:, 1], phase


def _biketime(r):
    d = _read("biketime", usecols=["start_time", "stop_time", "start_lat", "start_long"])
    d = d.sort_values("start_time")
    start, stop = (pd.to_datetime(d[c], utc=True) for c in ("start_time", "stop_time"))
    if start.duplicated().any() or not (stop > start).all():
        raise ValueError("Unexpected trip records")
    x = np.column_stack((start.dt.month, start.dt.day, start.dt.day_of_week,
                         start.dt.hour, start.dt.minute, d.start_lat, d.start_long))
    cutoff = start + pd.Timedelta(minutes=30)
    begin = ("2018-08-20", "2018-08-06", "2018-07-23")[r]
    phase = _phase(start.dt.strftime("%Y-%m-%d"), begin, "2018-10-01")
    phase[phase != _phase(cutoff.dt.strftime("%Y-%m-%d"), begin, "2018-10-01")] = -1
    return x, (stop > cutoff).to_numpy(), phase


def _rain5city(r):
    d = _read("rain5city").sort_values(["date", "city"])
    d["rain"] = d.events.str.contains("Rain", regex=False, na=False).astype(int)
    phase = _phase(d.date, ("2017-05-01", "2017-04-01", "2017-03-01")[r], "2017-08-01")
    day = pd.to_datetime(d.date)
    if d.duplicated(["city", "date"]).any() or not day.groupby(d.city).diff().dropna().dt.days.eq(1).all():
        raise ValueError("Expected complete city calendars")
    last = d.groupby([d.city, phase], sort=False)[list(_CLIMATE)].shift(1)
    phase[last.rain.isna().to_numpy()] = -1
    return np.column_stack((d.year, d.month, d.day, last)), d.rain.to_numpy(), phase


def _ricefarm(r):
    d = _read("ricefarm")
    if d.id.nunique() != 171 or d.groupby("id").region.nunique().max() != 1:
        raise ValueError("Farm crossing regions")
    test = d.region.isin(["wargabinangun", "sukaambit"])
    valid = d.region.eq(("ciwangi", "gunungwangi", "langan")[r])
    phase = np.select([valid, test], [1, 2], default=0).astype(np.int64)
    return d[list(_FARM)].to_numpy(), d.phosphate.gt(0.).to_numpy(), phase


_BUILDERS = dict(zip(TASKS, (_bundes, _birdwatch, _pwtfall, _esflow, _beantrade,
                             _biketime, _rain5city, _ricefarm), strict=True))


def _audit(x, y, phase):
    splits = tuple(np.flatnonzero(phase == j).astype(np.int64) for j in range(3))
    if (len(x) != len(y) or len(y) != sum(map(len, splits)) or len(y) < 800 or
            any(len(i) < 100 or set(y[i]) != {0, 1} for i in splits)):
        raise ValueError("Split size or class coverage")
    for z in (x, x.astype(np.float32)):
        if not np.isfinite(z).all():
            raise ValueError("Nonfinite features")
        z[z == 0.] = 0.
        key = z.view(f"V{z.strides[0]}").ravel()
        order = np.argsort(key, kind="stable")
        if np.any((key[order[:-1]] == key[order[1:]]) & (np.diff(phase[order]) != 0)):
            raise ValueError("Shared profile between roles")
    return splits


def load(task, replication=0):
    """Return X, y and the three exhaustive row index vectors, in role order."""
    if (task not in TASKS or isinstance(replication, bool) or
            not isinstance(replication, Integral) or replication not in (0, 1, 2)):
        raise ValueError("Expected a known task and replication 0, 1 or 2")
    x, y, phase = _BUILDERS[task](int(replication))
    keep = phase >= 0
    x = np.ascontiguousarray(x[keep], dtype=np.float64)
    y = np.ascontiguousarray(y[keep], dtype=np.int64)
    if x.shape != (len(y), len(FIELDS[task])) or not 4 <= x.shape[1] <= 64:
        raise ValueError("Unexpected feature width")
    return x, y, *_audit(x, y, phase[keep])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Download missing verified CSV files")
    if parser.parse_args().fetch:
        fetch()
    for t in TASKS:
        for r in range(3):
            x, y, *parts = load(t, r)
            print(t, r, x.shape, [(len(i), int(y[i].sum())) for i in parts])


if __name__ == "__main__":
    main()
