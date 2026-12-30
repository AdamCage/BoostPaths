"""Eleven public collections for study 251. Only --fetch may contact the network."""
import argparse
from hashlib import file_digest
from numbers import Integral
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
import shutil

import numpy as np
import pandas as pd


CACHE = Path(__file__).resolve().parents[2] / "outputs/corner251/bench"
SEED = 251011
_R = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/"
_T = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/16d1730d725ebda7d60573a4732284675c8b2447/data/"
SOURCES = {
    "ramen5": (_T+"2019/2019-06-04/ramen_ratings.csv", "92902a04f2f619f2fc68a44285754a91a94e03526ceece766523db9678ac5143"),
    "escwin": (_T+"2022/2022-05-17/eurovision.csv", "b78f5b18cc49e49134703e21540259c7b3c7ae183536da5aa29822b392d9e45c"),
    "kart30": (_T+"2021/2021-05-25/records.csv", "650d97ef437bf93b214ab04c18dc32534b31a3ea74770339ed1ecb86fd345f50"),
    "milkfall": (_T+"2019/2019-01-29/state_milk_production.csv", "14e0afbd982200b00466015476f72f119b0ea88e22ae5492ad8d509c4dce0d6b"),
    "brewfall": (_T+"2020/2020-03-31/beer_states.csv", "5c9a4252204ad9b79e4a314277b7d09bc3b2e92bfcf3a624afc0f14bf2730758"),
    "macprice": (_T+"2020/2020-12-22/big-mac.csv", "32305f2e9a5a800dfdf9e7b9d9704505df31897e2bcf503660f17a7c865b9f69"),
    "novasea": (_T+"2026/2026-03-31/ocean_temperature.csv", "ca9ed1ac30d91c82be2b0bc82f87fc9c1a3fa75681e05560918568696a52bd4e"),
    "clemfrost": (_R+"stevedata/clemson_temps.csv", "e71e67953c6060fc312100afee89d888354daab90fa62f5b0590230189474fab"),
    "vicload": (_R+"tsibbledata/vic_elec.csv", "21727117d26cf16384cbc9bfd895bb437cc797155646a39d1cc3feeff14da452"),
    "stockfall": (_R+"tsibbledata/aus_livestock.csv", "b79082a9bba4e6aef97516e6dc98fff2556ce22c765a1c81ac08251e4c2f8557"),
    "calls5": (_R+"fpp3/bank_calls.csv", "6e430180c3fa8a284e38b8367e9a7d6dae4921ca1b184cbaba7aae9b07a8f9a5"),
}
TASKS = tuple(SOURCES)


def _check(task, path):
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing. Run python -m research.corner251.bench --fetch")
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


_RAMEN_STYLE = ("Pack", "Bowl", "Cup", "Tray", "Box")
_RAMEN_ORIGIN = ("Japan", "South Korea", "Taiwan", "United States", "China",
                 "Thailand", "Hong Kong", "Malaysia", "Indonesia", "Vietnam", "Singapore")
_RAMEN_WORDS = ("spicy", "chicken", "curry", "beef", "seafood", "pork", "shrimp", "chili")
_REGIONS = ("Northeast", "Lake States", "Corn Belt", "Northern Plains", "Appalachian",
            "Southeast", "Delta States", "Southern Plains", "Mountain", "Pacific")
_PACKS = ("On Premises", "Bottles and Cans", "Kegs and Barrels")
_ANIMALS = ("Cattle (excl. calves)", "Pigs", "Sheep")
_STATES = ("New South Wales", "Queensland", "South Australia", "Tasmania", "Victoria", "Western Australia")
FIELD_GROUPS = {
    "ramen5": (*range(7), *([7]*len(_RAMEN_STYLE)), *([8]*len(_RAMEN_ORIGIN)),
               *([9]*len(_RAMEN_WORDS))),
    "milkfall": (*range(5), *([5]*len(_REGIONS))),
    "brewfall": (*range(5), 5, 5, 5),
    "stockfall": (*range(10), 10, 10, 10, *([11]*len(_STATES))),
}


def _flags(series, categories):
    return [series.eq(k).to_numpy() for k in categories]


def _progress(d, column, phase):
    """Previous count and success rate in the same role, with zero for no history."""
    groups = d.groupby([phase, d[column]], sort=False)
    count = groups.cumcount().to_numpy()
    successes = (groups["hit"].cumsum() - d.hit).to_numpy()
    return count, successes / np.maximum(count, 1)


def _ramen5(j):
    d = _read("ramen5").dropna(subset=["review_number", "stars", "style"])
    d = d[~d.review_number.duplicated(keep=False)].sort_values("review_number")
    d["country"] = d.country.replace({"USA":"United States", "Phlippines":"Philippines"})
    for c in ["brand", "variety"]:
        d[c] = d[c].str.strip().str.casefold()
    d = d.drop_duplicates(["brand", "variety", "style", "country"]).copy()
    d["hit"] = d.stars.eq(5.).astype(int)
    role = _phase(d.review_number, j, (2201, 2001, 1801), 2501)
    x = np.column_stack(((d.review_number-1)//100,
                         *_progress(d, "brand", role), *_progress(d, "style", role),
                         *_progress(d, "country", role),
                         *_flags(d["style"], _RAMEN_STYLE), *_flags(d.country, _RAMEN_ORIGIN),
                         *(d.variety.str.contains(word, regex=False) for word in _RAMEN_WORDS)))
    return x, d.hit.to_numpy(), role


def _escwin(j):
    cols = ["year", "section", "artist_country", "host_country", "running_order", "winner"]
    d = _read("escwin", usecols=cols)
    d = d[(d.year >= 1957) & d.year.ne(2020) & d.section.isin(["final", "grand-final"])]
    d = d.sort_values(["year", "running_order"])
    if d.duplicated(["year", "artist_country"]).any():
        raise ValueError("Repeated entrant in a final")
    d["hit"] = d.winner.astype(int)
    role = _phase(d.year, j, (2003, 1999, 1995), 2011)
    total = d.groupby("year").year.transform("size")
    count, wins = _progress(d, "artist_country", role)
    last = d.groupby([role, d.artist_country]).year.diff().fillna(0.)
    x = np.column_stack((d.year, d.running_order, total, d.running_order/total,
                         d.artist_country == d.host_country, count, wins, last))
    return x, d.hit.to_numpy(), role


def _kart30(j):
    keys = ["track", "type", "shortcut"]
    d = _read("kart30", usecols=[*keys, "date", "time"])
    d["date"] = pd.to_datetime(d.date)
    d = d.groupby([*keys, "date"], as_index=False).agg(seconds=("time", "min"), updates=("time", "size"))
    starts = (2015, 2013, 2011)
    role = _phase(d.date.dt.year, j, starts, 2018)
    by = d.groupby([role.copy(), *(d[k] for k in keys)], sort=False)
    gap = by.date.diff().dt.days.fillna(0.)
    nxt = (by.date.shift(-1)-d.date).dt.days
    end = pd.to_datetime([f"{starts[j]}-01-01", "2018-01-01", d.date.max()+pd.Timedelta(days=1)])
    complete = (d.date+pd.Timedelta(days=30)) < end[role]
    x = np.column_stack((d.date.dt.year, d.date.dt.month, d.date.dt.day,
                         d.type.eq("Single Lap"), d.shortcut.eq("Yes"), d.seconds,
                         d.updates, by.cumcount(), gap))
    role[~complete.to_numpy()] = -1
    return x, nxt.le(30).to_numpy(), role


def _milkfall(j):
    d = _read("milkfall").sort_values(["state", "year"])
    role = _phase(d.year, j, (1999, 1997, 1995), 2008)
    hist = _lag(d, ["state"], "year", ["milk_produced"], (1, 2, 3, 4), role)
    x = np.column_stack((d.year, hist, *_flags(d.region, _REGIONS)))
    return x, d.milk_produced.to_numpy() < hist[:, 0], role


def _brew_roles(states, j):
    ordered = np.random.default_rng(SEED).permutation(np.unique(states))
    valid = np.random.default_rng(SEED+j+1).permutation(ordered[10:])[:9]
    return np.where(np.isin(states, ordered[:10]), 2, np.isin(states, valid)).astype(np.int64)


def _brewfall(j):
    d = _read("brewfall")
    d = d[d.state != "total"].sort_values(["state", "type", "year"])
    role = _brew_roles(d.state, j)
    hist = _lag(d, ["state", "type"], "year", ["barrels"], (1, 2, 3, 4), role)
    role[d.barrels.isna().to_numpy()] = -1
    x = np.column_stack((d.year, hist, *_flags(d.type, _PACKS)))
    return x, d.barrels.to_numpy() < hist[:, 0], role


def _macprice(j):
    d = _read("macprice", usecols=["date", "iso_a3", "currency_code", "local_price", "dollar_ex", "dollar_price"])
    d = d.sort_values(["iso_a3", "date"])
    date = pd.to_datetime(d.date)
    d["period"] = pd.factorize(d.date, sort=True)[0]
    role = _phase(date.dt.year*100+date.dt.month, j, (201401, 201301, 201201), 201707)
    hist = _lag(d, ["iso_a3", "currency_code"], "period", ["local_price", "dollar_ex", "dollar_price"],
                (1, 2), role)
    return np.column_stack((date.dt.year, date.dt.month, hist)), d.local_price.to_numpy() > hist[:, 0], role


def _novasea(j):
    depth = "sensor_depth_at_low_tide_m"
    temp = "mean_temperature_degree_c"
    d = _read("novasea").sort_values([depth, "date"])
    date = pd.to_datetime(d.date)
    d["days"] = (date-pd.Timestamp("2018-01-01")).dt.days
    role = _phase(date.dt.year*100+date.dt.month, j, (202301, 202207, 202201), 202401)
    hist = _lag(d, [depth], "days", [temp, "sd_temperature_degree_c"], (1, 2, 3, 5, 7, 14), role)
    x = np.column_stack((date.dt.year, date.dt.month, date.dt.day, d[depth], hist))
    return x, d[temp].to_numpy() > hist[:, 8], role


def _clemfrost(j):
    d = _read("clemfrost").sort_values("date")
    date = pd.to_datetime(d.date)
    d["days"] = (date-pd.Timestamp("1930-01-01")).dt.days
    role = _phase(date.dt.year, j, (1989, 1984, 1979), 2004)
    hist = _lag(d, [], "days", ["tmin", "tmax"], (1, 2, 3, 4, 5, 6, 7, 14), role)
    role[d.tmin.isna().to_numpy()] = -1
    x = np.column_stack((date.dt.year, date.dt.month, date.dt.day, hist))
    return x, d.tmin.to_numpy() <= 32., role


def _vicload(j):
    d = _read("vicload")
    ts = pd.to_datetime(d.Time, utc=True)
    # Use one reading per elapsed hour. Never join on ambiguous local hours.
    d = d[ts.dt.minute.eq(0)].sort_values("Time")
    utc = pd.to_datetime(d.Time, utc=True)
    d["tick"] = (utc-pd.Timestamp("2011-01-01", tz="UTC"))//pd.Timedelta(hours=1)
    local = pd.to_datetime(d.Date)
    role = _phase(local.dt.year*100+local.dt.month, j, (201309, 201307, 201305), 201405)
    hist = _lag(d, [], "tick", ["Demand", "Temperature"], (1, 2, 3, 24, 48, 168, 336), role)
    x = np.column_stack((local.dt.year, local.dt.month, local.dt.day, local.dt.day_of_week,
                         utc.dt.hour, d.Holiday, hist))
    return x, d.Demand.to_numpy() > hist[:, 10], role


def _stockfall(j):
    d = _read("stockfall")
    d = d[d.Animal.isin(_ANIMALS) & d.State.isin(_STATES)].copy()
    d["year"] = d.Month.str[:4].astype(int)
    months = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
    d["month"] = d.Month.str[-3:].map({v:i+1 for i,v in enumerate(months)})
    d["tick"] = d.year*12+d.month
    d = d.sort_values(["Animal", "State", "tick"])
    role = _phase(d.year, j, (2003, 2001, 1999), 2010)
    hist = _lag(d, ["Animal", "State"], "tick", ["Count"], (2, 3, 4, 6, 11, 12, 13, 24), role)
    x = np.column_stack((d.year, d.month, hist, *_flags(d.Animal, _ANIMALS), *_flags(d.State, _STATES)))
    return x, d.Count.to_numpy() < hist[:, 5], role


def _calls5(j):
    d = _read("calls5").sort_values("DateTime")
    moment = pd.to_datetime(d.DateTime, utc=True)
    d["date"] = moment.dt.normalize()
    d["minute"] = moment.dt.hour*60 + moment.dt.minute
    role = _phase(moment.dt.month*100+moment.dt.day, j, (701, 615, 601), 901)
    hist = _lag(d, ["date"], "minute", ["Calls"], (1, 2, 3, 4, 5, 6, 9, 12), role, step=5)
    x = np.column_stack((moment.dt.month, moment.dt.day, moment.dt.day_of_week, d.minute, hist))
    return x, d.Calls.to_numpy()*3 > hist[:, :3].sum(axis=1), role


_BUILDERS = dict(zip(TASKS, (_ramen5, _escwin, _kart30, _milkfall, _brewfall, _macprice, _novasea,
                             _clemfrost, _vicload, _stockfall, _calls5), strict=True))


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
