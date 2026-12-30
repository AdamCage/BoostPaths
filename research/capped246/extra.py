"""Five fixed non-UCI tasks. Only the explicit --fetch option uses the network."""
import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import ssl
import subprocess
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.datasets import load_svmlight_file


CACHE = Path(__file__).resolve().parents[2] / "outputs/capped246/extra"
TASKS = ("ijcnn1", "svmguide1", "nba", "txhousing", "clarklake")
SEED = 246011
_LIB = "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/"
_RD = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/"
_NBA = "https://raw.githubusercontent.com/fivethirtyeight/data/4c1ff5e3aef1816ae04af63218015066e186c147/nba-elo/"
SOURCES = {
    "ijcnn1.bz2": (_LIB + "ijcnn1.bz2", "450dee8470b168e47b9fae1fc160396b8a809c675737837fce3acd51dcdc0481"),
    "ijcnn1.t.bz2": (_LIB + "ijcnn1.t.bz2", "acd1db430684fdd3f0c768ecc49aa8e749d0004fc117611220c2aa576a7b6a24"),
    "svmguide1": (_LIB + "svmguide1", "2b9ab55b6236f62cee6b7739b52f9e7cb033771f39b9c22c1f1790d80ef14d7f"),
    "svmguide1.t": (_LIB + "svmguide1.t", "f9c2fd4c725172aeb4476fc1e2327d537f7fbc2f53f49dfd073f80efbe1ba8f7"),
    "nbaallelo.csv": (_NBA + "nbaallelo.csv", "d46ed3540ee8d9eca31b3e94cc8c777e0be5156173d814ebf65b8195e8d616bc"),
    "txhousing.csv": (_RD + "ggplot2/txhousing.csv", "dcd1d3d019f3a29dd4d3906334e05bc9080d9f2f52f10d302e9f6c258592a53d"),
    "Chicago.csv": (_RD + "modeldata/Chicago.csv", "1a95c62b6fe8268583f0d66a4304640d23d313d50cb211b1ded8ebe621e9b109"),
}
_STATIONS = ("Austin", "Quincy_Wells", "Belmont", "Archer_35th", "Oak_Park", "Western",
             "Clark_Lake", "Clinton", "Merchandise_Mart", "Irving_Park", "Washington_Wells",
             "Harlem", "Monroe", "Polk", "Ashland", "Kedzie", "Addison", "Jefferson_Park",
             "Montrose", "California")
_HOUSING = ("sales", "volume", "median", "listings", "inventory")
_HISTORY = ("played", "rest_days", "points10", "against10", "wins10")
FIELDS = {
    "ijcnn1": tuple(f"x{i}" for i in range(1, 23)),
    "svmguide1": ("x1", "x2", "x3", "x4"),
    "nba": ("season", "month", "playoffs", *(s + f for s in ("home_", "away_") for f in _HISTORY)),
    "txhousing": ("year", "month", *(f"{c}_lag{lag}" for lag in (3, 12) for c in _HOUSING)),
    "clarklake": ("year", "month", "day", "weekday", *(c + "_lag14" for c in _STATIONS)),
}


def _check_file(name, path):
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing. Run python -m research.capped246.extra --fetch")
    if sha256(path.read_bytes()).hexdigest() != SOURCES[name][1]:
        raise ValueError(f"{name} SHA-256 mismatch")
    return path


def _cached(name):
    return _check_file(name, CACHE / name)


def _download(url, path):
    try:
        with urlopen(url, timeout=120) as source, path.open("wb") as target:
            shutil.copyfileobj(source, target)
    except URLError as error:
        # Some Windows installations can build the NTU certificate chain only
        # in the system TLS client. Both transports require certificate checks.
        curl = shutil.which("curl")
        if not curl or not isinstance(error.reason, ssl.SSLCertVerificationError):
            raise
        subprocess.run([curl, "-q", "--fail", "--silent", "--show-error", "--max-time",
                        "120", "--proto", "=https", "--output", str(path), url], check=True)


def fetch():
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, (url, _) in SOURCES.items():
        dest = CACHE / name
        if not dest.exists():
            with NamedTemporaryFile(dir=CACHE, delete=False) as tmp:
                path = Path(tmp.name)
            try:
                _download(url, path)
                _check_file(name, path)
                try:
                    dest.hardlink_to(path)
                except FileExistsError:
                    pass
            finally:
                path.unlink(missing_ok=True)
        _cached(name)


def _libsvm(name, width, n, negative):
    x, y = load_svmlight_file(str(_cached(name)), n_features=width, zero_based=False)
    if len(y) != n or set(y) != {negative, 1}:
        raise ValueError("Unexpected LIBSVM sample")
    return x.toarray(), (y == 1).astype(np.int64)


def _ijcnn1():
    x, y = _libsvm("ijcnn1.bz2", 22, 49990, -1)
    test, yt = _libsvm("ijcnn1.t.bz2", 22, 91701, -1)
    if not np.array_equal(x[:-1, 13:], x[1:, 12:21]):
        raise ValueError("Rolling window order changed")
    cut = len(y) * 4 // 5
    phase = (np.arange(len(y)) >= cut).astype(np.int64)
    # Drop ten window centers on the earlier side of each boundary.
    phase[cut-10:cut] = phase[-10:] = -1
    return np.vstack((x, test)), np.r_[y, yt], np.r_[phase, np.full(len(yt), 2)]


def _svmguide1():
    x, y = _libsvm("svmguide1", 4, 3089, 0)
    test, yt = _libsvm("svmguide1.t", 4, 4000, 0)
    profiles, inverse = np.unique(x, axis=0, return_inverse=True)
    order = np.random.Generator(np.random.PCG64(SEED)).permutation(len(profiles))
    phase = np.isin(inverse.ravel(), order[:len(order)//5]).astype(np.int64)
    return np.vstack((x, test)), np.r_[y, yt], np.r_[phase, np.full(len(yt), 2)]


def _nba():
    # Only use completed earlier games of that team in that season. No ratings.
    fields = ("game_id", "lg_id", "year_id", "date_game", "is_playoffs", "team_id",
              "pts", "opp_id", "opp_pts", "game_location", "game_result")
    d = pd.read_csv(_cached("nbaallelo.csv"), encoding="latin-1", usecols=fields)
    d = d.loc[(d.lg_id == "NBA") & (d.year_id >= 1977)].copy()
    d["date"] = pd.to_datetime(d.date_game, format="%m/%d/%Y")
    ambiguous = (d.duplicated(["team_id", "date"], keep=False) |
                 (d.game_id.str[:8] != d.date.dt.strftime("%Y%m%d")))
    d = d.loc[~d.game_id.isin(d.loc[ambiguous, "game_id"])].sort_values(["date", "game_id"])
    if (d.duplicated(["date", "team_id"]).any() or not d.groupby("game_id").size().eq(2).all()
            or not d.game_result.eq("W").eq(d.pts > d.opp_pts).all()):
        raise ValueError("Unexpected game structure")
    d["win"] = (d.pts > d.opp_pts).astype(int)
    team = d.groupby(["year_id", "team_id"], sort=False)
    d["played"] = team.cumcount()
    d["rest_days"] = team["date"].diff().dt.days - 1
    # Cumulative total immediately before t minus that before t-10.
    for col, field in zip(("pts", "opp_pts", "win"), _HISTORY[2:], strict=True):
        prior = team[col].cumsum() - d[col]
        d[field] = prior.groupby([d.year_id, d.team_id]).diff(10)
    home = d.loc[d.game_location == "H"].set_index("game_id")
    away = d.loc[d.game_location == "A"].set_index("game_id").loc[home.index]
    if not (home.team_id.eq(away.opp_id) & home.opp_id.eq(away.team_id) &
            home.pts.eq(away.opp_pts) & home.opp_pts.eq(away.pts)).all():
        raise ValueError("Broken home/away pairing")
    x = np.column_stack((home.year_id, home.date.dt.month, home.is_playoffs,
                         home[list(_HISTORY)], away[list(_HISTORY)]))
    phase = np.searchsorted([2001, 2008], home.year_id, side="right")
    phase[(home.played < 10) | (away.played < 10)] = -1
    return x, home.win.to_numpy(), phase


def _txhousing():
    d = pd.read_csv(_cached("txhousing.csv")).sort_values(["year", "month", "city"])
    months = 12 * d.year + d.month
    if d.duplicated(["city", "year", "month"]).any() or not months.groupby(d.city).diff().dropna().eq(1).all():
        raise ValueError("Expected one contiguous monthly series per district")
    phase = np.searchsorted([2008, 2012], d.year, side="right")
    # Both the lagged inputs and the two sales observations stay in the same era.
    groups = d.groupby([d.city, phase])[list(_HOUSING)]
    quarter, year = groups.shift(3), groups.shift(12)
    x = np.column_stack((d.year, d.month, quarter, year))
    phase[~np.isfinite(x).all(axis=1) | d.sales.isna()] = -1
    return x, (d.sales > year.sales).to_numpy(), phase


def _clarklake():
    d = pd.read_csv(_cached("Chicago.csv"), usecols=["date", "ridership", *_STATIONS])
    date = pd.to_datetime(d.date, format="%Y-%m-%d")
    if (not date.diff().iloc[1:].eq(pd.Timedelta(days=1)).all() or
            not np.array_equal(d.ridership.to_numpy()[:-14], d.Clark_Lake.to_numpy()[14:])):
        raise ValueError("Inconsistent two-week lag")
    x = np.column_stack((date.dt.year, date.dt.month, date.dt.day, date.dt.day_of_week, d[list(_STATIONS)]))
    phase = np.searchsorted([2011, 2014], date.dt.year, side="right")
    phase[phase != np.searchsorted([2011, 2014], (date - pd.Timedelta(days=14)).dt.year, side="right")] = -1
    return x, (d.ridership > d.Clark_Lake).to_numpy(), phase


_BUILDERS = dict(zip(TASKS, (_ijcnn1, _svmguide1, _nba, _txhousing, _clarklake), strict=True))


def load(task):
    """Return all retained rows and disjoint, exhaustive indices of the three splits."""
    if task not in TASKS:
        raise ValueError(f"Unknown extra task {task!r}")
    x, y, phase = _BUILDERS[task]()
    keep = phase >= 0
    x = np.ascontiguousarray(x[keep], dtype=np.float64)
    y = np.ascontiguousarray(y[keep], dtype=np.int64)
    phase = phase[keep]
    splits = tuple(np.flatnonzero(phase == i).astype(np.int64) for i in range(3))
    if (x.shape != (len(y), len(FIELDS[task])) or not np.isfinite(x).all()
            or len(y) != sum(map(len, splits)) or any(set(y[i]) != {0, 1} for i in splits)):
        raise ValueError(f"Invalid panel {task}")
    # Compare complete rows, including the precision used by float32 predictors.
    for z in (x, x.astype(np.float32)):
        z[z == 0] = 0  # Canonicalize signed zero before byte comparison.
        key = z.view(f"V{z.strides[0]}").ravel()
        order = np.argsort(key, kind="stable")
        if np.any((key[order[:-1]] == key[order[1:]]) & (np.diff(phase[order]) != 0)):
            raise ValueError(f"Profile shared by two partitions in {task}")
    return x, y, *splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Download missing pinned inputs first")
    if parser.parse_args().fetch:
        fetch()
    for name in TASKS:
        x, y, *parts = load(name)
        print(name, x.shape, [(len(i), int(y[i].sum())) for i in parts])


if __name__ == "__main__":
    main()
