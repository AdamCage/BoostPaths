"""Nine public sources outside UCI. Only --fetch may contact the network."""
import argparse
from hashlib import file_digest
from numbers import Integral
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
import shutil

import numpy as np
import pandas as pd


CACHE = Path(__file__).resolve().parents[2] / "outputs/pooled248/bench"
SEED = 248011
_R = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/"
_T = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/16d1730d725ebda7d60573a4732284675c8b2447/data/"
SOURCES = {
    "brandpick": (_R+"Ecdat/Cracker.csv", "d87ba2a9aad203ee19414f2b7eabf7aee1be0732883ee6ad74fb07041dd79636"),
    "sandduo": (_T+"2020/2020-05-19/vb_matches.csv", "62972d860d522ecd23a35518733c70e28b91e839b835aaeb48c8ebffea510486"),
    "bwaysell": (_T+"2020/2020-04-28/grosses.csv", "1e383807947d11121737abe21c3b134011b878c5bd8a8cc4c6bc4e7cc7b04e4d"),
    "roadslow": (_T+"2024/2024-12-03/A64_traffic.csv", "530f4d6505eeab26219912019f837055e59c069f92537ebd5183734fbefc01a3"),
    "deair": (_T+"2022/2022-07-12/flights.csv", "ac5b426a1762c6eeb554c886f0e51ab61a7705e268cc1c285564e4a7f5611d4a"),
    "parkfall": (_T+"2019/2019-09-17/national_parks.csv", "5f484ca0a2388588010a6a1e06871e40df92f705ec715dee2369d3c7a0a994ad"),
    "gasstep": (_T+"2025/2025-07-01/weekly_gas_prices.csv", "8ff6e674e29e9ecfda69d3d918f6e3fcd659c824d813375f71b660bb74afd8ec"),
    "autrips": (_R+"tsibble/tourism.csv", "80fea92d524abad94e0957a9c79de72ee9f265f02732bb5f696ff0d1093f10e3"),
    "ausales": (_R+"tsibbledata/aus_retail.csv", "82e57a40d6ad5853fb7ecd69b11c1f7197fbf044700e97697b068a222dc5140f"),
}
TASKS = tuple(SOURCES)
FIELD_GROUPS = {}
_THEATRE = ["weekly_gross", "avg_ticket_price", "seats_sold", "seats_in_theatre",
            "pct_capacity", "performances", "previews"]
_ROAD = ["Total Volume", "Avg mph", "0 - 10 mph", "11 - 15 mph", "16 - 20 mph",
         "0 - 520 cm", "521 - 660 cm", "661 - 1160 cm", "1160+ cm"]
_INDUSTRIES = ("Clothing retailing", "Electrical and electronic goods retailing", "Liquor retailing",
               "Supermarket and grocery stores", "Takeaway food services", "Department stores",
               "Hardware, building and garden supplies retailing", "Newspaper and book retailing")


def _check(task, path):
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing. Run python -m research.pooled248.bench --fetch")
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


def _brandpick(j):
    d = _read("brandpick")
    x = d.drop(columns=["rownames", "id", "choice"]).to_numpy(dtype=np.float64)
    buyers = np.random.default_rng(SEED).permutation(d.id.unique())
    valid = np.random.default_rng(SEED+j+1).permutation(buyers[34:])[:26]
    part = np.select([d.id.isin(buyers[:34]), d.id.isin(valid)], [2, 1], default=0).astype(np.int64)
    # Keep an offer in its earliest role only, without selecting on the target.
    code = np.unique(x.astype(np.float32), axis=0, return_inverse=True)[1]
    earliest = np.full(len(x), 2)
    np.minimum.at(earliest, code, part)
    part[part != earliest[code]] = -1
    return x, d.choice.eq("private").to_numpy(), part


def _sandduo(j):
    names = ["w_player1", "w_player2", "l_player1", "l_player2"]
    d = _read("sandduo", usecols=["year", "date", "circuit", "gender", *names])
    people = [d[c].str.strip().str.casefold() for c in names]
    different = np.ones(len(d), dtype=bool)
    for i, col in enumerate(people):
        for prior in people[:i]:
            different &= col.ne(prior).to_numpy()
    d = d.loc[different].reset_index(drop=True)
    people = [s.loc[different].reset_index(drop=True) for s in people]
    phase = _phase(d.year, j, (2013, 2012, 2011), 2016)
    # Team A is the team containing the alphabetically first player.
    won = ((people[0] < people[2]) & (people[0] < people[3]) |
           (people[1] < people[2]) & (people[1] < people[3])).to_numpy()
    records = pd.concat([pd.DataFrame(dict(person=s, year=d.year, group=d.gender,
                           phase=phase, win=int(i < 2))) for i, s in enumerate(people)])
    stats = records.groupby(["phase", "year", "group", "person"], sort=False).win.agg(["size", "sum"])
    def previous(person):
        key = pd.MultiIndex.from_arrays([phase, d.year-1, d.gender, person])
        return stats.reindex(key, fill_value=0).to_numpy()
    # Within team, use the same label-independent ordering as across teams.
    def team(a, b):
        x, y = previous(a), previous(b)
        return np.where((a < b).to_numpy()[:, None], np.column_stack((x, y)), np.column_stack((y, x)))
    w, l = team(*people[:2]), team(*people[2:])
    record = np.where(won[:, None], np.column_stack((w, l)), np.column_stack((l, w)))
    phase[d.year.isin(d.year.groupby(phase).min()).to_numpy()] = -1
    x = np.column_stack((d.year, pd.to_datetime(d.date).dt.month, d.gender.eq("W"), d.circuit.eq("FIVB"), record))
    return x, won, phase


def _bwaysell(j):
    d = _read("bwaysell").sort_values(["week_ending", "show", "theatre"])
    day = pd.to_datetime(d.week_ending)
    part = _phase(day.dt.year, j, (2009, 2008, 2007), 2014)
    d["t"] = (day-pd.Timestamp("1985-01-01")).dt.days
    history = _lag(d, ["show", "theatre"], "t", _THEATRE, (1, 2), part, step=7)
    return np.column_stack((day.dt.year, day.dt.month, day.dt.day, history)), d.pct_capacity.ge(1).to_numpy(), part


def _roadslow(j):
    d = _read("roadslow").sort_values(["Report Date", "Time Interval", "SiteId"])
    day = pd.to_datetime(d["Report Date"])
    d["t"] = day.dt.day*96+d["Time Interval"]
    part = _phase(day.dt.day, j, (22, 21, 20), 26)
    # Require the preceding reading, not the current average speed.
    history = _lag(d, ["SiteId"], "t", _ROAD, (1, 2), part)
    part[d["0 - 10 mph"].isna().to_numpy()] = -1
    x = np.column_stack((day.dt.day, day.dt.day_of_week, d["Time Interval"], d.Latitude, d.Longitude, history))
    return x, d["0 - 10 mph"].gt(0).to_numpy(), part


def _deair(j):
    c = ["FLT_DATE", "APT_ICAO", "STATE_NAME", "FLT_DEP_1", "FLT_ARR_1", "FLT_TOT_1"]
    d = _read("deair", usecols=c)
    d = d.loc[d.STATE_NAME.eq("Germany")].sort_values(["FLT_DATE", "APT_ICAO"])
    day = pd.to_datetime(d.FLT_DATE, utc=True)
    d["t"] = (day-pd.Timestamp("2016-01-01", tz="UTC")).dt.days
    part = _phase(d.FLT_DATE, j, ("2020-04-01", "2020-01-01", "2019-10-01"), "2021-04-01")
    history = _lag(d, ["APT_ICAO"], "t", ["FLT_DEP_1", "FLT_ARR_1"], (1, 2, 7, 14), part)
    if not (d.FLT_DEP_1+d.FLT_ARR_1).eq(d.FLT_TOT_1).all():
        raise ValueError("Unexpected flight totals")
    x = np.column_stack((day.dt.year, day.dt.month, day.dt.day, day.dt.day_of_week, history))
    return x, d.FLT_TOT_1.to_numpy() > history[:, 4:6].sum(axis=1), part


def _parkfall(j):
    d = _read("parkfall", usecols=["year", "unit_code", "visitors"])
    d = d.loc[d.year.ne("Total")].drop_duplicates().astype({"year": int}).sort_values(["year", "unit_code"])
    part = _phase(d.year, j, (1999, 1996, 1993), 2007)
    history = _lag(d, ["unit_code"], "year", ["visitors"], (1, 2, 3, 4), part)
    part[d.visitors.isna().to_numpy()] = -1
    return np.column_stack((d.year, history)), d.visitors.to_numpy() < history[:, 0], part


def _gasstep(j):
    d = _read("gasstep")
    d = d.loc[d.fuel.eq("gasoline") & d.formulation.eq("all") & d.grade.isin(
        ["regular", "midgrade", "premium"])].sort_values(["date", "grade"])
    day = pd.to_datetime(d.date)
    d["t"] = (day-pd.Timestamp("1990-01-01")).dt.days
    phase = _phase(day.dt.year, j, (2016, 2015, 2014), 2020)
    history = _lag(d, ["grade"], "t", ["price"], range(1, 9), phase, step=7)
    x = np.column_stack((day.dt.year, day.dt.month, day.dt.day, history))
    return x, d.price.to_numpy() > history[:, 0], phase


def _autrips(j):
    d = _read("autrips").sort_values(["Quarter", "Region", "Purpose"])
    year, q = d.Quarter.str[:4].astype(int), d.Quarter.str[-1].astype(int)
    part = _phase(year, j, (2011, 2010, 2009), 2014)
    d["t"] = year*4+q
    history = _lag(d, ["Region", "Purpose"], "t", ["Trips"], (2, 3, 4, 5), part)
    return np.column_stack((year, q, history)), d.Trips.eq(0.).to_numpy(), part


def _ausales(j):
    d = _read("ausales")
    d = d.loc[d.Industry.isin(_INDUSTRIES) & d.Month.str[:4].lt("1998")].copy()
    months = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
    d["month"] = d.Month.str[5:].map({v: i+1 for i, v in enumerate(months)})
    d["year"] = d.Month.str[:4].astype(int)
    d["t"] = d.year*12+d.month
    d = d.sort_values(["t", "Series ID"])
    part = _phase(d.year, j, (1992, 1991, 1990), 1995)
    history = _lag(d, ["Series ID"], "t", ["Turnover"], (3, 4, 5, 11, 12, 13, 14), part)
    return np.column_stack((d.year, d.month, history)), d.Turnover.to_numpy() < history[:, 4], part


_BUILDERS = dict(zip(TASKS, (_brandpick, _sandduo, _bwaysell, _roadslow, _deair, _parkfall,
                             _gasstep, _autrips, _ausales), strict=True))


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
