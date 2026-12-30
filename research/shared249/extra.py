"""Six independent public collections for study 249. Only --fetch uses the network."""
import argparse
from hashlib import file_digest
from numbers import Integral
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd


CACHE = Path(__file__).resolve().parents[2] / "outputs/shared249/extra"
SEED = 249011
_K = "https://www.kaggle.com/api/v1/datasets/download/"
SOURCES = {
    "basketweek": ("orders.zip", "https://raw.githubusercontent.com/subwaymatch/instacart-dataset-2017/"
                   "9b91813aeb8cba06896ef3ff441c3c43b441b792/orders.csv.zip",
                   "ae55f875a36f51dcfe062e5676f2c4cbde92ea41e3e96e10db999cc8ed0b94bc"),
    "olistlate": ("olist.zip", _K+"olistbr/brazilian-ecommerce",
                  "967e41e04fc306fe604e2a693f488995a8b41e5047418f8a5c8e4abd6deca784"),
    "steamos": ("steam.zip", _K+"nikdavis/steam-store-games",
                "ffcaf8ec3c58d61305bac07b03c257fa2aed7d9a14a61370e109bebd69707be3"),
    "atprank": ("atp.zip", _K+"gmadevs/atp-matches-dataset",
                "4ce45719ec35ec6b387db9431c7bba987bded95a0ff476ecf0aeb499bf3ce4e7"),
    "nhlhome": ("nhl.zip", _K+"martinellis/nhl-game-data/game.csv",
                "0bf857593811473bb55d738dc4d77f3d515f41a266f1a6f101c222e13c902641"),
    "deload": ("power.csv", "https://data.open-power-system-data.org/time_series/2020-10-06/"
               "time_series_60min_singleindex.csv",
               "6a7f2bc571314cbf9c321cc03437691cd4be95c3a6f075e60ff99e8035c704c8"),
}
TASKS = tuple(SOURCES)
GENRES = ("Indie", "Action", "Casual", "Adventure", "Strategy", "Simulation", "RPG", "Sports", "Racing")
FIELD_GROUPS = {"steamos": tuple(range(7)) + (7,)*len(GENRES),
                "atprank": tuple(range(8)) + (8,)*3}


def _check(t, path=None):
    if path is None:
        path = CACHE/SOURCES[t][0]
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing. Run python -m research.shared249.extra --fetch")
    with path.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != SOURCES[t][2]:
            raise ValueError(f"{t} SHA-256 mismatch")
    return path


def fetch():
    CACHE.mkdir(parents=True, exist_ok=True)
    for t, (name, url, _) in SOURCES.items():
        dest = CACHE/name
        if not dest.exists():
            with NamedTemporaryFile(dir=CACHE, delete=False) as handle:
                tmp = Path(handle.name)
            try:
                with urlopen(url, timeout=180) as src, tmp.open("wb") as target:
                    shutil.copyfileobj(src, target)
                _check(t, tmp)
                try:
                    dest.hardlink_to(tmp)
                except FileExistsError:
                    pass
            finally:
                tmp.unlink(missing_ok=True)
        _check(t)


def _require(ok):
    if not ok:
        raise ValueError("Unexpected source content or design")


def _phase(a, j, starts, test):
    return np.searchsorted([starts[j], test], a, side="right").astype(np.int64)


def _basketweek(file, j):
    cols = ["user_id", "order_number", "order_dow", "order_hour_of_day", "days_since_prior_order"]
    d = pd.read_csv(file.open("orders.csv"), usecols=cols)[cols]
    d = d.loc[d.order_number <= 4].sort_values(["user_id", "order_number"])
    _require(len(d) == 206209*4 and not d.duplicated(cols[:2]).any())
    ids = np.random.default_rng(SEED).permutation(206209)[:120000]
    data = d.to_numpy().reshape(-1, 4, len(cols))[ids]
    _require((data[:, :, 0] == data[:, :1, 0]).all() and (data[:, :, 1] == np.arange(1, 5)).all())
    x = np.column_stack((data[:, :3, 2], data[:, :3, 3], data[:, 1:3, 4]))
    _require(np.isfinite(data[:, 3, 4]).all())
    return x, data[:, 3, 4] <= 7, None


def _olistlate(file, j):
    def read(name, cols):
        return pd.read_csv(file.open("olist_"+name+"_dataset.csv"), usecols=cols.split())
    d = read("orders", "order_id customer_id order_purchase_timestamp order_delivered_customer_date "
             "order_estimated_delivery_date")
    buyers = read("customers", "customer_id customer_unique_id")
    items = read("order_items", "order_id price freight_value")
    cost = items.groupby("order_id").agg(lines=("price", "size"), amount=("price", "sum"),
                                        freight=("freight_value", "sum"), largest=("price", "max"))
    d = d.merge(buyers, on="customer_id", validate="1:1").join(cost, on="order_id", how="inner")
    d = d.sort_values(["order_purchase_timestamp", "order_id"]).drop_duplicates("customer_unique_id")
    time = pd.to_datetime(d.order_purchase_timestamp)
    promise = pd.to_datetime(d.order_estimated_delivery_date)
    deadline = promise + pd.Timedelta(days=1)
    actual = pd.to_datetime(d.order_delivered_customer_date)
    edges = [pd.Timestamp(z) for z in ("2018-02-01", "2018-01-01", "2017-12-01")]
    bounds = pd.to_datetime(["2017-01-01", edges[j], "2018-05-01", "2018-09-01"])
    phase = np.searchsorted(bounds.values, time, side="right")-1
    # Keep only target windows ending within the same part, including a full promised day.
    ok = ((time >= bounds[0]) & (time < bounds[-1]) & (deadline > time)
          & (deadline <= bounds.take(np.minimum(phase+1, 3))))
    phase[~ok.to_numpy()] = -1
    x = np.column_stack((time.dt.year, time.dt.month, time.dt.day, time.dt.day_of_week,
                         time.dt.hour, (promise-time.dt.normalize()).dt.days,
                         d.lines, d.amount, d.freight, d.largest))
    return x, (~(actual < deadline)).to_numpy(), phase


def _steamos(file, j):
    d = pd.read_csv(file.open("steam.csv"))
    _require(d.appid.is_unique)
    d = d[d.developer.notna() & ~d.developer.str.contains(";", na=False)].copy()
    d["studio"] = d.developer.str.strip().str.casefold()
    d["title"] = d.name.str.strip().str.casefold()
    d = d.sort_values("appid").drop_duplicates("studio").drop_duplicates("title")
    date = pd.to_datetime(d.release_date)
    genres = d.genres.str.split(";").apply(set)
    x = np.column_stack((date.dt.year, date.dt.month, date.dt.day,
                         d.english, d.required_age, d.achievements, d.price,
                         *(genres.map(lambda s: item in s) for item in GENRES)))
    return x, d.platforms.str.split(";").map(lambda s: "linux" in s).to_numpy(), None


def _atprank(file, j):
    cols = ["tourney_id", "match_num", "tourney_level", "tourney_date", "surface", "draw_size",
            "best_of", "winner_rank", "loser_rank", "winner_rank_points", "loser_rank_points", "score"]
    frames = []
    for season in range(2005, 2014):
        a = pd.read_csv(file.open(f"atp_matches_{season}.csv"), encoding="latin1", usecols=cols)
        _require(not a.duplicated(["tourney_id", "match_num"]).any())
        a["season"] = season
        frames.append(a)
    d = pd.concat(frames, ignore_index=True).dropna()
    d = d.loc[d.tourney_level.isin(["A", "G", "M", "F"]) & d.winner_rank.ne(d.loser_rank)
              & ~d.score.str.contains("[a-zA-Z/]")]
    _require(d.surface.isin(["Hard", "Clay", "Grass", "Carpet"]).all())
    ranking = d[["winner_rank", "loser_rank"]].to_numpy()
    points = d[["winner_rank_points", "loser_rank_points"]].to_numpy()
    order = np.argsort(ranking, axis=1)
    rank = np.take_along_axis(ranking, order, axis=1)
    points = np.take_along_axis(points, order, axis=1)
    y = order[:, 0] == 0
    month = pd.to_datetime(d.tourney_date.astype(str), format="%Y%m%d").dt.month
    x = np.column_stack((d.season, month, d.draw_size, d.best_of, rank, points,
                         *(d.surface.eq(s) for s in ("Clay", "Grass", "Carpet"))))
    return x, y, _phase(d.season, j, (2011, 2010, 2009), 2012)


def _nhlhome(file, j):
    d = pd.read_csv(file.open("game.csv"))
    d = d.loc[d.type.eq("R") & d.season.between(20052006, 20172018)].copy()
    d = d.sort_values("date_time_GMT").reset_index(drop=True)
    _require(d.game_id.is_unique and d.home_goals.ne(d.away_goals).all())
    season = d.season//10000
    date = pd.to_datetime(d.date_time_GMT, utc=True)
    y = d.home_goals.gt(d.away_goals)
    _require(d.outcome.str.startswith("home win").eq(y).all())

    def teams(home):
        team = d.home_team_id if home else d.away_team_id
        for_, against = (d.home_goals, d.away_goals) if home else (d.away_goals, d.home_goals)
        return pd.DataFrame(dict(team=team, season=season, time=date, goals=for_,
                                 conceded=against, win=for_ > against, site=int(home)))
    games = pd.concat([teams(True), teams(False)]).sort_values("time")
    g = games.groupby(["season", "team"], sort=False)
    lag = (games.time-g.time.shift()).dt.total_seconds()/3600
    _require(lag.dropna().gt(8).all())
    h = sum(g[["goals", "conceded", "win"]].shift(i).astype(float) for i in range(1, 6))
    h["rest"] = lag
    sides = [h.loc[games.site.eq(k)].sort_index().to_numpy() for k in (1, 0)]
    x = np.column_stack((season, date.dt.month, date.dt.day, date.dt.day_of_week, date.dt.hour, *sides))
    phase = _phase(season, j, (2014, 2013, 2012), 2015)
    phase[~np.isfinite(x).all(axis=1)] = -1
    return x, y.to_numpy(), phase


def _deload(file, j):
    cols = ["utc_timestamp", "DE_load_actual_entsoe_transparency", "DE_load_forecast_entsoe_transparency"]
    d = pd.read_csv(file, usecols=cols)[cols]
    date = pd.to_datetime(d.utc_timestamp, utc=True)
    _require(date.diff().dropna().eq(pd.Timedelta(hours=1)).all())
    phase = _phase(date.dt.year*100+date.dt.month, j, (201804, 201801, 201710), 201901)
    phase[date.dt.year < 2015] = -1
    # History restarts at each split boundary. No current realised load as input.
    by_part = d.groupby(phase.copy(), sort=False)[cols[1:]]
    x = np.column_stack((date.dt.year, date.dt.month, date.dt.day, date.dt.day_of_week, date.dt.hour,
                         d[cols[2]], by_part.shift(168), by_part.shift(336)))
    phase[~np.isfinite(x).all(axis=1) | d[cols[1]].isna().to_numpy()] = -1
    return x, d[cols[1]].gt(d[cols[2]]).to_numpy(), phase


_BUILDERS = dict(zip(TASKS, (_basketweek, _olistlate, _steamos, _atprank, _nhlhome, _deload), strict=True))


def _random(y, j):
    phase = np.zeros(len(y), dtype=np.int64)
    for label in (0, 1):
        ids = np.flatnonzero(y == label)
        ids = np.random.default_rng([SEED, label]).permutation(ids)
        n = len(ids)//5
        phase[ids[:n]] = 2
        tail = np.random.default_rng([SEED, label, j+1]).permutation(ids[n:])
        phase[tail[:len(tail)//5]] = 1
    return phase


def load(task, replication=0):
    if (task not in TASKS or isinstance(replication, bool)
            or not isinstance(replication, Integral) or replication not in (0, 1, 2)):
        raise ValueError("Expected a known collection and replication 0, 1 or 2")
    j = int(replication)
    path = _check(task)
    if task == "deload":
        x, y, role = _deload(path, j)
    else:
        with ZipFile(path) as file:
            x, y, role = _BUILDERS[task](file, j)
    if role is not None:
        mask = role >= 0
        x, y, role = x[mask], y[mask], role[mask]
    x = np.ascontiguousarray(x, dtype=np.float64)
    y = np.ascontiguousarray(y, dtype=np.int64)
    short = x.astype(np.float32)
    _require(np.isfinite(x).all() and np.isfinite(short).all() and 4 <= x.shape[1] <= 64)
    short[short == 0] = 0.
    key = short.view(f"V{short.strides[0]}").ravel()
    if role is None:
        # Keep the first profile in input order without consulting its label.
        ids = np.sort(np.unique(key, return_index=True)[1])
        x, y = x[ids], y[ids]
        role = _random(y, j)
    else:
        order = np.argsort(key, kind="stable")
        _require(not ((key[order[1:]] == key[order[:-1]]) & (np.diff(role[order]) != 0)).any())
    parts = tuple(np.flatnonzero(role == i).astype(np.int64) for i in range(3))
    _require(len(y) == sum(map(len, parts)) and all(len(a) >= 100 and set(y[a]) == {0, 1} for a in parts))
    return x, y, *parts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Download missing verified files")
    if parser.parse_args().fetch:
        fetch()
    for task in TASKS:
        for j in range(3):
            x, y, *idx = load(task, j)
            print(task, j, x.shape, [(len(i), int(y[i].sum())) for i in idx], flush=True)


if __name__ == "__main__":
    main()
