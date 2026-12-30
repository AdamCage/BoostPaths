"""Independent, non-UCI numerical classification tasks for study 247."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import shutil
import tarfile
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd


CACHE = Path(__file__).resolve().parents[2] / "outputs/guarded247/bench"
_BIO = ("https://raw.githubusercontent.com/michelbierlaire/biogeme/"
        "0af4fd8f773c1db1dbab7b523a1137afa329fabf/src/biogeme/data/data/")
_KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/"
SOURCES = {
    "swissmetro.dat": (_BIO + "swissmetro.dat",
                       "27432693cf052985d79a950b4b888be3efca798fc89b0d3ffefe40608ede00f2"),
    "optima.dat": (_BIO + "optima.dat",
                   "78448c51d116020c33a13a85de690a6d2e8650418e26fc86a7ae32b2f631601c"),
    "hill.csv.gz": ("https://github.com/maks-sh/scikit-uplift-data/releases/download/"
                    "hillstrom-v1/hillstorm_no_indices.csv.gz",
                    "bab6578f60db5d792f1c2372c502f029152a5249cf5ea84390f3b7f885d7234f"),
    "lol.zip": (_KAGGLE + "bobbyscience/league-of-legends-diamond-ranked-games-10-min",
                "c8e33a173f956e4c8a901732497085b891487bfdcb965d9e87a164ec4fb89ba9"),
    "ta_feng.zip": (_KAGGLE + "chiranjivdas09/ta-feng-grocery-dataset",
                    "aacd37a048aa6e5b814d7c5301a27ad6fad7a478c6116b6e24eaeb6ac618516a"),
    "mooc.tar.gz": ("https://snap.stanford.edu/data/act-mooc.tar.gz",
                    "6829e169e12eaef2d3abcabeb545e8aef6f639ab13a6f28911d41859f2709922"),
    "ml1m.zip": (_KAGGLE + "odedgolden/movielens-1m-dataset",
                 "395e13ac878c54d2e99ad493369600c042113ed36d0a76c5731f715e53de7451"),
}
SEED = 247011


def _check_file(name, path):
    if not path.is_file():
        raise FileNotFoundError(f"{name} missing. Run python -m research.guarded247.bench --fetch")
    with path.open("rb") as f:
        digest = sha256()
        while block := f.read(1 << 20):
            digest.update(block)
    if digest.hexdigest() != SOURCES[name][1]:
        raise ValueError(f"{name} SHA-256 mismatch")
    return path


def _cached(name):
    return _check_file(name, CACHE / name)


def fetch():
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, (url, _) in SOURCES.items():
        dest = CACHE / name
        if not dest.exists():
            with NamedTemporaryFile(dir=CACHE, delete=False) as tmp:
                path = Path(tmp.name)
            try:
                with urlopen(url, timeout=120) as source, path.open("wb") as target:
                    shutil.copyfileobj(source, target)
                _check_file(name, path)
                try:
                    dest.hardlink_to(path)
                except FileExistsError:
                    pass
            finally:
                path.unlink(missing_ok=True)
        _cached(name)


def _require(ok, msg):
    if not ok:
        raise ValueError(msg)


def _indicators(frame, spec):
    columns = {}
    for key, levels in spec.items():
        _require(frame[key].isin(levels).all(), f"Unexpected category {key}")
        for level in levels[1:]:
            columns[f"{key}_{level}"] = frame[key].eq(level).astype(int)
    return pd.DataFrame(columns, index=frame.index)


def _swissmetro():
    d = pd.read_csv(_cached("swissmetro.dat"), sep="\t")
    _require(len(d) == 10728 and d.groupby("ID").size().eq(9).all(), "Swissmetro IDs")
    d = d.loc[d.CHOICE.isin([1, 2, 3])]
    cols = "TRAIN_TT TRAIN_CO TRAIN_HE SM_TT SM_CO SM_HE SM_SEATS CAR_AV CAR_TT CAR_CO GA FIRST".split()
    return d[cols], d.CHOICE.eq(2), d.ID


def _optima():
    d = pd.read_csv(_cached("optima.dat"), sep="\t")
    d = d.loc[d.Choice.isin([0, 1, 2])]
    _require(len(d) == 1906 and d.ID.nunique() == 1486, "Optima IDs")
    cols = ("UrbRur frequency NbCar NbMoto NbBicy HalfFareST LineRelST GenAbST "
            "AreaRelST OtherST CarAvail").split()
    d = d.loc[(d[cols] >= 0).all(axis=1)]
    hot = _indicators(d, {"TypeCommune": (1, 2, 4, 5, 6, 7, 8, 9), "TripPurpose": (-1, 1, 2, 3)})
    return d[cols].join(hot), d.Choice.eq(1), d.ID


def _hillstrom():
    d = pd.read_csv(_cached("hill.csv.gz"))
    _require(len(d) == 64000, "Hillstrom sample")
    hot = _indicators(d, {"zip_code": ("Urban", "Surburban", "Rural"),
                          "channel": ("Web", "Multichannel", "Phone"),
                          "segment": ("No E-Mail", "Mens E-Mail", "Womens E-Mail")})
    return d[["recency", "history", "mens", "womens", "newbie"]].join(hot), d.visit, None


def _ranked10():
    d = pd.read_csv(_cached("lol.zip"))
    _require(len(d) == d.gameId.nunique() == 9879, "Game ID")
    # Keep one copy of each kill count. Omit totals replicated as per-minute rates.
    metrics = ("WardsPlaced WardsDestroyed Kills Assists Dragons Heralds TowersDestroyed "
               "TotalGold AvgLevel TotalExperience TotalMinionsKilled TotalJungleMinionsKilled").split()
    cols = ["blueFirstBlood", *(s + m for s in ("blue", "red") for m in metrics)]
    return d[cols], d.blueWins, None


def _tafeng():
    cols = "TRANSACTION_DT CUSTOMER_ID PRODUCT_SUBCLASS PRODUCT_ID AMOUNT SALES_PRICE".split()
    d = pd.read_csv(_cached("ta_feng.zip"), usecols=cols)
    d["date"] = pd.to_datetime(d.TRANSACTION_DT, format="%m/%d/%Y")
    start = pd.Timestamp("2001-02-01")
    _require(len(d) == 817741 and d.date.between("2000-11-01", "2001-02-28").all()
             and not d.isna().any().any(), "Ta Feng time range")
    early = d.loc[d.date < start].copy()
    early["weekend"] = early.date.dt.day_of_week >= 5
    x = early.groupby("CUSTOMER_ID").agg(
        n=("date", "size"), days=("date", "nunique"), first=("date", "min"), last=("date", "max"),
        products=("PRODUCT_ID", "nunique"), classes=("PRODUCT_SUBCLASS", "nunique"),
        quantity=("AMOUNT", "sum"), peak=("AMOUNT", "max"), spend=("SALES_PRICE", "sum"),
        largest=("SALES_PRICE", "max"), weekend=("weekend", "sum"))
    for name in ("first", "last"):
        x[name] = (start - x[name]).dt.days
    for m in (11, 12, 1):
        counts = early[early.date.dt.month == m].groupby("CUSTOMER_ID").size()
        x[f"lines_{m}"] = counts.reindex(x.index, fill_value=0)
    return x, x.index.isin(d.loc[d.date >= start, "CUSTOMER_ID"]), None


def _moocweek():
    with tarfile.open(_cached("mooc.tar.gz"), "r:gz") as archive:
        block = archive.extractfile("act-mooc/mooc_actions.tsv")
        d = pd.read_csv(BytesIO(block.read()), sep="\t")
    _require(len(d) == d.ACTIONID.nunique() == 411749 and d.TIMESTAMP.min() == 0
             and d.TIMESTAMP.is_monotonic_increasing, "MOOC event log")
    week = 7 * 86400
    early = d.loc[d.TIMESTAMP < week].copy()
    early["day"] = early.TIMESTAMP // 86400
    early["hour"] = early.TIMESTAMP // 3600
    early["gap"] = early.groupby("USERID").TIMESTAMP.diff().fillna(0)
    x = early.groupby("USERID").agg(
        n=("TARGETID", "size"), activities=("TARGETID", "nunique"), days=("day", "nunique"),
        hours=("hour", "nunique"), first=("TIMESTAMP", "min"), last=("TIMESTAMP", "max"),
        longest=("gap", "max"), typical=("gap", "median"))
    counts = early.groupby(["USERID", "day"]).size().unstack(fill_value=0)
    for j in range(7):
        x[f"day_{j}"] = counts[j]
    later = d.loc[(d.TIMESTAMP >= week) & (d.TIMESTAMP < 2*week), "USERID"]
    return x, x.index.isin(later), None


def _ml1m():
    with ZipFile(_cached("ml1m.zip")) as archive:
        ratings = pd.read_csv(archive.open("ratings.dat"), sep=":", header=None, usecols=[0, 2, 4, 6])
        movies = pd.read_csv(archive.open("movies.dat"), sep="::", header=None, encoding="latin-1",
                             engine="python", names=["movie", "title", "genres"])
    ratings.columns = ["user", "movie", "rating", "timestamp"]
    d = ratings.sort_values(["user", "timestamp", "movie"])
    _require(len(d) == 1000209 and d.user.nunique() == 6040 and movies.movie.is_unique
             and not d.duplicated(["user", "movie"]).any(), "MovieLens sample")
    cutoff = d.groupby("user").nth(9).set_index("user").timestamp
    past = d.timestamp <= d.user.map(cutoff)
    # First later timestamp. Break ties without looking at any rating at this instant.
    t = d[~past].drop_duplicates("user").set_index("user")
    early = d[past]
    x = early.groupby("user").agg(
        n=("rating", "size"), earliest=("timestamp", "min"), latest=("timestamp", "max"),
        instants=("timestamp", "nunique"), mean=("rating", "mean"),
        lowest=("rating", "min"), highest=("rating", "max"))
    _require(len(t) == 6040 and (t.timestamp > x.latest).all(), "MovieLens anchor")
    x["span"] = x.latest - x.earliest
    x["wait"] = t.timestamp - x.latest
    x = x.drop(columns=["earliest", "latest"])
    for k in range(1, 6):
        x[f"stars_{k}"] = early.rating.eq(k).groupby(early.user).sum()
    # Static genre vocabulary from the published data dictionary.
    movies = movies.set_index("movie").loc[t.movie]
    genres = ("Action Adventure Animation Children's Comedy Crime Documentary Drama Fantasy "
              "Film-Noir Horror Musical Mystery Romance Sci-Fi Thriller War Western").split()
    tags = movies.genres.str.split("|", regex=False)
    for genre in genres:
        x[genre] = tags.apply(lambda v: genre in v).to_numpy()
    day = pd.to_datetime(t.timestamp, unit="s", utc=True).dt.tz_localize(None).dt.normalize()
    return x, t.rating.ge(4), day


_BUILDERS = {
    "swissmetro": _swissmetro, "optima": _optima, "hillstrom": _hillstrom,
    "ranked10": _ranked10, "tafeng": _tafeng, "moocweek": _moocweek, "ml1m": _ml1m,
}
TASKS = tuple(_BUILDERS)
# A categorical column, including the multi-valued set of genres, is one
# player in the substitution game. Historical counts remain separate fields.
FIELD_GROUPS = {
    "optima": tuple(range(11)) + (11,)*7 + (12,)*3,
    "hillstrom": tuple(range(5)) + (5, 5, 6, 6, 7, 7),
    "ml1m": tuple(range(12)) + (12,)*18,
}
_FIXED = {"swissmetro", "optima"}
_DATES = {"ml1m": ("2000-11-25", ("2000-11-20", "2000-11-15", "2000-11-01"))}


def _profiles(x):
    z = np.ascontiguousarray(x, dtype=np.float32)
    _require(np.isfinite(z).all(), "Nonfinite float32 inputs")
    z[z == 0] = 0
    return np.unique(z.view(f"V{z.strides[0]}").ravel(), return_inverse=True)[1].ravel()


def _bind(keys, respondents):
    """Connect all respondents sharing at least one complete float32 profile."""
    parent = list(range(len(keys)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for values in (keys, respondents):
        first = {}
        for i, value in enumerate(values):
            parent[root(i)] = root(first.setdefault(value, i))
    return np.array([root(i) for i in range(len(keys))])


def _subset(groups, seed):
    labels = np.unique(groups)
    return np.random.Generator(np.random.PCG64(seed)).permutation(labels)[:len(labels)//5]


def _prepare(task):
    frame, target, info = _BUILDERS[task]()
    x = np.ascontiguousarray(frame, dtype=np.float64)
    y = np.ascontiguousarray(target, dtype=np.int64)
    _require(x.ndim == 2 and 4 <= x.shape[1] <= 64 and 800 <= len(x) <= 300000
             and y.shape == (len(x),) and np.isfinite(x).all()
             and np.array_equal(y, target) and np.isin(y, [0, 1]).all(), "Invalid arrays")
    keys = _profiles(x)
    if task in _DATES:
        # Keep the first date for each profile, retaining same-date duplicates.
        day = info.to_numpy(dtype="datetime64[D]")
        first = pd.Series(day).groupby(keys).transform("min").to_numpy()
        take = day == first
        return x[take], y[take], keys[take], day[take]
    groups = _bind(keys, info) if task in _FIXED else keys
    return x, y, keys, groups


def _roles(task, prepared, replication):
    x, y, keys, groups = prepared
    seed = SEED + replication
    if task in _DATES:
        test, valid = _DATES[task]
        phase = np.searchsorted(np.array([valid[replication], test], dtype="datetime64[D]"),
                                groups, side="right")
    else:
        test = _subset(groups, SEED if task in _FIXED else seed)
        dev = groups[~np.isin(groups, test)]
        val = _subset(dev, seed + 100)
        phase = np.where(np.isin(groups, test), 2, np.isin(groups, val).astype(int))
    parts = tuple(np.flatnonzero(phase == j).astype(np.int64) for j in range(3))
    order = np.argsort(keys)
    _require(all(len(i) >= 100 and set(y[i]) == {0, 1} for i in parts)
             and not np.any((np.diff(keys[order]) == 0) & (np.diff(phase[order]) != 0)),
             "Invalid split")
    return x, y, *parts


def load(task, replication=0):
    """Return X, y and a partition into train, validation and test row offsets."""
    if task not in TASKS or type(replication) is not int or replication not in (0, 1, 2):
        raise ValueError(f"Unknown task or replication {task!r}, {replication!r}")
    return _roles(task, _prepare(task), replication)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Download missing archives")
    if parser.parse_args().fetch:
        fetch()
    for task in TASKS:
        prepared = _prepare(task)
        for rep in range(3):
            x, y, *parts = _roles(task, prepared, rep)
            print(task, rep, x.shape, [(len(i), int(y[i].sum())) for i in parts])


if __name__ == "__main__":
    main()
