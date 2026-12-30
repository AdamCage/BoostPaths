"""Eight public collections for study 250. Only --fetch may contact the network."""
import argparse
from hashlib import file_digest
from numbers import Integral
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
import shutil

import numpy as np
import pandas as pd


CACHE = Path(__file__).resolve().parents[2] / "outputs/common250/bench"
SEED = 250011
_R = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/"
_T = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/16d1730d725ebda7d60573a4732284675c8b2447/data/"
SOURCES = {
    "ewf": (_T+"2024/2024-07-16/ewf_matches.csv", "2ea52d2b6bd426b22cae6c934ffb1e471a2f408e2fbd6a1f83cfea53e343a141"),
    "sevens": (_T+"2022/2022-05-24/sevens.csv", "6265eb228de4eb40630854a9b7cd9c3b4c11c8abbcd95b6a4e496b8c779e4fb2"),
    "emmy": (_T+"2021/2021-09-21/nominees.csv", "4631dc57451dccc281bfe1cab0ab5e7f23b67dda1c9dc2f22bf7b2ddd04e366d"),
    "spi9": (_T+"2022/2022-06-14/drought.csv", "30ca824146cb80ef02170a34cc06e423962c8de3b662b88ddf2975a4fa5d0a2b"),
    "msrs": (_T+"2022/2022-12-13/state_retail.csv", "74052d21019e17d2ffabfff95d9a0ec688e14bc5b05b8c0ccf5b216ae74b79e6"),
    "melwalk": (_R+"tsibble/pedestrian.csv", "1f2441c60ef76b894673509fa942a663520c8b644b652a845ffe83c173d7ea11"),
    "noxrise": (_R+"robustbase/NOxEmissions.csv", "40a1fa82f0b032cc9b711e297f19112c63a2b3cb15c486a8e2e6bc8c73d349e1"),
    "cartrade": (_R+"stevedata/eq_passengercars.csv", "156b2be51599ac4c16867ce8b6366c3419b66945c1df7faf7d95e1649feac086"),
}
TASKS = tuple(SOURCES)


def _check(task, path):
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing. Run python -m research.common250.bench --fetch")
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


_COMPETITIVE = (r"actor|actress|^Outstanding (?:Comedy|Drama|Limited|Variety|Reality|Miniseries|"
                r"Television Movie)|writing|directing|cinematography|picture editing|"
                r"music composition|technical direction")
_CATEGORIES = ("drama", "comedy", "series", "writing", "directing", "actor", "actress",
               "supporting", "reality", "music", "cinematography", "technical", "editing", "variety")
_INDUSTRIES = (441, 442, 443, 444, 445, 446, 447, 448, 451, 452, 453)
FIELD_GROUPS = {
    "emmy": (*range(7), *([7]*len(_CATEGORIES))),
    "msrs": (*range(10), *([10]*len(_INDUSTRIES))),
}


def _history(period, date, one, two, gf, ga):
    """Prior team form. All fixtures on the same day see the same history."""
    def side(team, goals, against):
        return pd.DataFrame(dict(period=period, team=team, date=date, played=1,
                                 gf=goals, ga=against, win=(goals > against).astype(int),
                                 tie=(goals == against).astype(int)))

    sides = side(one, gf, ga), side(two, ga, gf)
    keys = ["period", "team", "date"]
    daily = pd.concat(sides).groupby(keys, sort=True).sum()
    prior = daily.groupby(level=[0, 1]).cumsum() - daily
    pieces = []
    for s in sides:
        past = prior.reindex(pd.MultiIndex.from_frame(s[keys])).to_numpy(dtype=float, copy=True)
        past[:, 1:] /= np.maximum(1., past[:, :1])
        pieces.append(past)
    return np.column_stack(pieces)


def _ewf(j):
    d = _read("ewf")
    d = d[d.note.isna()].sort_values(["date", "match_id"])
    date = pd.to_datetime(d.date)
    if not d.home_team_win.eq(d.home_team_score > d.away_team_score).all():
        raise ValueError("Invalid match result")
    phase = _phase(d.season.str[:4].astype(int), j, (2020, 2019, 2018), 2021)
    hist = _history(d.season, date, d.home_team_id, d.away_team_id,
                    d.home_team_score, d.away_team_score)
    x = np.column_stack((date.dt.year, date.dt.month, date.dt.day, d.tier, hist))
    return x, d.home_team_win.to_numpy(), phase


def _sevens(j):
    d = _read("sevens")
    d = d[(d.date <= "2022-05-24") & ~d.notes.str.contains("unknown|not known", case=False, na=False)].copy()
    a, b = [d[k].str.strip().str.casefold() for k in ("team_1", "team_2")]
    u, v = [pd.to_numeric(d[k], errors="coerce") for k in ("score_1", "score_2")]
    # Team order in the file may be related to the winner.
    d["left"], d["right"] = a.where(a < b, b), b.where(a < b, a)
    d["gf"], d["ga"] = u.where(a < b, v), v.where(a < b, u)
    keys = ["date", "left", "right"]
    d = d[(a != b) & ~d.duplicated(keys, keep=False)].dropna(subset=["gf", "ga"]).sort_values(keys)
    date = pd.to_datetime(d.date)
    phase = _phase(date.dt.year, j, (2018, 2017, 2016), 2019)
    hist = _history(date.dt.year, date, d.left, d.right, d.gf, d.ga)
    phase[(hist[:, 0] == 0) | (hist[:, 5] == 0)] = -1
    x = np.column_stack((date.dt.year, date.dt.month, date.dt.day, hist))
    return x, (d.gf > d.ga).to_numpy(), phase


def _emmy(j):
    d = _read("emmy", usecols=["year", "category", "title", "type"])
    # Do not let juried categories with winners but no shortlist enter any statistics.
    d = d[(d.year >= 2007) & (d.year != 2014) & d.category.str.contains(_COMPETITIVE, case=False)]
    keys = ["year", "category", "title"]
    d = d.assign(win=d.type.eq("Winner")).groupby(keys).win.max().reset_index()
    d["size_cat"] = d.groupby(["year", "category"]).title.transform("size")
    title = d.groupby(["year", "title"]).size_cat
    cats = d.groupby("year").category.transform("nunique")
    words = [d.category.str.contains(w, case=False, regex=False) for w in _CATEGORIES]
    x = np.column_stack((d.year, d.size_cat, title.transform("size"), cats,
                         title.transform("mean"), title.transform("min"), title.transform("max"), *words))
    phase = _phase(d.year, j, (2017, 2016, 2015), 2019)
    phase[(d.size_cat < 2).to_numpy()] = -1
    return x, d.win.to_numpy(), phase


def _spi9(j):
    d = _read("spi9")
    d["year"] = d.DATE.str[2:6].astype(int)
    d["month"] = d.DATE.str[6:8].astype(int)
    d = d[d.year.between(1955, 2021) & d["-9"].eq(0)].sort_values(["state", "DATE"])
    d["t"] = d.year*12+d.month-1
    phase = _phase(d.year, j, (2000, 1998, 1996), 2010)
    # First eight months may still depend on rainfall before this role.
    start = np.array([1955, (2000, 1998, 1996)[j], 2010])[phase]*12
    phase[(d.t.to_numpy() < start+8)] = -1
    hist = _lag(d, ["state"], "t", ["D0", "D1", "D2", "D3", "D4", "W1", "W3"],
                (1, 2, 3, 6, 12), phase)
    return np.column_stack((d.year, d.month, hist)), d.D3.to_numpy() > 0, phase


def _state_roles(fips, j):
    states = np.random.default_rng(SEED).permutation(np.unique(fips))
    val = np.random.default_rng(SEED+j+1).permutation(states[10:])[:8]
    return np.where(np.isin(fips, states[:10]), 2, np.isin(fips, val)).astype(np.int64)


def _msrs(j):
    d = _read("msrs")
    d = d[d.fips.ne(0) & d.naics.isin(_INDUSTRIES)].sort_values(["fips", "naics", "year", "month"])
    fields = ["change_yoy", "change_yoy_se"]
    d[fields] = d[fields].apply(pd.to_numeric, errors="coerce")
    d["t"] = d.year*12+d.month
    role = _state_roles(d.fips, j)
    hist = _lag(d, ["fips", "naics"], "t", fields, (3, 4, 5, 6), role)
    role[d.change_yoy.isna().to_numpy()] = -1
    x = np.column_stack((d.year, d.month, hist, *(d.naics == k for k in _INDUSTRIES)))
    return x, d.change_yoy.to_numpy() < 0, role


def _melwalk(j):
    sensors = ("Southern Cross Station", "QV Market-Elizabeth St (West)")
    d = _read("melwalk")
    d = d[d.Sensor.isin(sensors)].sort_values(["Sensor", "Date_Time"])
    date = pd.to_datetime(d.Date)
    t = pd.to_datetime(d.Date_Time, utc=True)
    d["tick"] = (t-pd.Timestamp("2014-01-01", tz="UTC"))//pd.Timedelta(hours=1)
    phase = _phase(date.dt.year*100+date.dt.month, j, (201603, 201602, 201601), 201608)
    hist = _lag(d, ["Sensor"], "tick", ["Count"], (1, 2, 3, 24, 48, 168, 336), phase)
    x = np.column_stack((date.dt.year, date.dt.month, date.dt.day, date.dt.day_of_week,
                         d.Time, d.Sensor == sensors[0], hist))
    return x, d.Count.to_numpy() > hist[:, 5], phase


def _noxrise(j):
    d = _read("noxrise").sort_values("rownames")
    phase = _phase(d.julday, j, (615, 595, 575), 665)
    hist = _lag(d, ["julday"], "rownames", ["LNOx", "LNOxEm", "sqrtWS"], (1, 2, 3, 4), phase)
    return np.column_stack((d.julday, hist)), d.LNOx.to_numpy() > hist[:, 0], phase


def _cartrade(j):
    d = _read("cartrade")
    fields = ["Trade value of exports", "Unit value of exports"]
    d = d[d.category.isin(fields)].pivot(index=["country", "year"], columns="category",
                                        values="value").reset_index()
    phase = _phase(d.year, j, (1995, 1993, 1991), 2004)
    hist = _lag(d, ["country"], "year", fields, (2, 3, 4, 5), phase)
    phase[d[fields[0]].isna().to_numpy()] = -1
    return np.column_stack((d.year, hist)), d[fields[0]].to_numpy() < hist[:, 0], phase


_BUILDERS = dict(zip(TASKS, (_ewf, _sevens, _emmy, _spi9, _msrs, _melwalk,
                             _noxrise, _cartrade), strict=True))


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
