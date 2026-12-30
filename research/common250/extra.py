"""Nine public collections for study 250. Only --fetch uses the network."""
import argparse
import json
import re
from hashlib import file_digest, sha256
from numbers import Integral
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd


CACHE = Path(__file__).resolve().parents[2] / "outputs/common250/extra"
SEED = 250011
_K = "https://www.kaggle.com/api/v1/datasets/download/"
_AFL = ("https://raw.githubusercontent.com/akareen/AFL-Data-Analysis/"
        "c71299ef01958e5454dc4583c6787775f9e14b53/data/matches/")
_MAT = ("https://huggingface.co/datasets/smgjch/Matbench/resolve/"
        "1300b8003d4f13a75696197494dc67bbf0b4f5d7/")
SOURCES = {
    "race.zip": (_K+"gdaley/hkracing",
                 "c7cf1924ea2a3708b1186213bd5b55a6ed71c0493cca05a6689fa0da66d63f84"),
    "play.zip": (_K+"lava18/google-play-store-apps",
                    "ae4909376ad01d8d9fa19a5cad9b50ddf116ff0d881f144177e9c427d1e7b59f"),
    "csgo.zip": (_K+"christianlillelund/csgo-round-winner-classification",
                    "78d7e5b842610cb24f2f675cf0a087076d8c4f460cf73d67f3b44699ca81ff9a"),
    "vg.zip": (_K+"gregorut/videogamesales",
                    "cf9218805732e909bee6ccf78b5838ec24f0ace119c29ed94e4ae1dbf58a0ee1"),
    "retail.zip": (_K+"retailrocket/ecommerce-dataset/events.csv",
                    "b605e916a9379585d4a0a3f3c76abe7e5be4ed178b73d969e89061a2340ae191"),
    "glass.json": (_MAT+"matbench_glass.json",
                    "97e6b6a66e886a0b846b9ff8795a1c64058a1ffe0e626761ae29af59780592a6"),
    "metal.json": (_MAT+"matbench_expt_is_metal.json",
                    "d49792c873b6c0ba92be576c2d6f53b48d655f95f1d8871b84393f24e6605239"),
    "solar.zip": (_K+"anikannal/solar-power-generation-data",
                    "fecbfdd22aca74bd5e89c56e7ef5de4a06a02e00bc5125e6fd64ff3855690c32"),
}
_AFL_HASHES = (
    "0719dd992b4b3ea26c8e2201b8fe6ffdb0eb83da41b1814ce16472f324ca6afd",
    "8f69d0daee5c844879622f32c2255f899fc371d7ad9667ef5707059b1657475d",
    "47566932cd558470418102e535928e847747771eac311742b7a870b03f318ccd",
    "278129bd00747b3adbc09cf95f0eebc079523e8d33b386be49d5eeaf4952cc50",
    "e574d184da9b2d0869f3827142c39dcf259bd0f64ef28fca6fa479cc1c2f658f",
    "7bec6fbce8adc144b9babf5b24a754e28df1cd0c611da0c427957a3dd1967b70",
    "3aeb80b5da3c11a9a576a3ecbd930a26bff6a8fbea466c0f4a2d325c8173536b",
    "8fd2b368617a98ad86dfc2030ee68a5af55fc95872b1e0b4422a6bd9d10d43c0",
    "8c3b00bc4f35ed027f2a814f7427d4dffb7d5ac53a846df1b133dfb27a2d489a",
    "4a1eb50cdfecb89ba041c91442269b1eb8e265f3d89ca3f07fa86c6fdfcc7e33",
    "a67d0c718193623a2f573bf6c395408d5bc480d57b5e5b152ac4215fcfea49cf",
    "f325bdccead184947f1dc79163694c14adf50d196b272e4ec943c1fd739b3e9e",
    "2b578e840daaa02a71d5dd51d7ed47448d0cc1bc15abb0e7baef1b81a89243cc",
    "a3a4f160a2e6976e9c0f7e5f37a28bb7b90a6df765671f96e1778e2784fe7db3",
    "c378b7e27c855ee44fafb8d4573e5c0133ba6f12a5036f37fb23fdd99366b0a9",
    "f20989f4fcedb8efc52a82f0a53483a0a31cd18bdf4534e404e454dad770b2d3",
    "8b62eede85ac2b89cb96a9a226fb13c043d7b366987716de6e7e431f837bb3bd",
    "4c55db19be025df95c5fd6f39ca91b2f3cdf5220a6f026459411c09aab91d4e0",
    "7e6eee2f89132acfe4fc11cbca7ffdcf87eed90e3b9c22298eda650a17bbb6e0",
    "2f6c317a52639f5d3418ea9214229ea9171acf6e86272d7455b70deb81f0437c",
)
for _year, _hash in enumerate(_AFL_HASHES, 2005):
    SOURCES[f"afl{_year}.csv"] = (_AFL+f"matches_{_year}.csv", _hash)

TASKS = ("roundct", "appfee", "cartday", "aflhalf", "sungain", "consolejp",
         "metglass", "zmetal", "hklead")
_APP = ("ART_AND_DESIGN AUTO_AND_VEHICLES BEAUTY BOOKS_AND_REFERENCE BUSINESS COMICS COMMUNICATION "
        "EDUCATION ENTERTAINMENT EVENTS FOOD_AND_DRINK HOUSE_AND_HOME LIBRARIES_AND_DEMO LIFESTYLE "
        "SHOPPING PHOTOGRAPHY SPORTS TRAVEL_AND_LOCAL TOOLS PERSONALIZATION PRODUCTIVITY WEATHER "
        "VIDEO_PLAYERS NEWS_AND_MAGAZINES MAPS_AND_NAVIGATION").split()
_CONSOLE = ("NES", "GB", "SNES", "N64", "GBA", "GC", "DS", "Wii", "3DS", "WiiU")
_GENRE = ("Sports", "Platform", "Racing", "Role-Playing", "Puzzle", "Misc", "Shooter",
          "Simulation", "Action", "Fighting", "Adventure", "Strategy")
_PUBLISHER = ("Nintendo", "Sega", "Electronic Arts", "Activision", "Ubisoft", "Capcom",
              "Konami Digital Entertainment", "Namco Bandai Games", "THQ", "Square Enix",
              "Atari", "Take-Two Interactive", "Tecmo Koei", "Disney Interactive Studios")
_CLASS = (0, 1, 2, 3, 4, 5, 6, 11, 12, 13)

FIELD_GROUPS = {
    "appfee": tuple(range(5))+(5,)*len(_APP),
    "consolejp": (0,)+(1,)*len(_CONSOLE)+(2,)*len(_GENRE)+(3,)*len(_PUBLISHER),
    "hklead": tuple(range(8))+(8,)*len(_CLASS),
}


def _check(t, path=None):
    if path is None:
        path = CACHE/t
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing. Run python -m research.common250.extra --fetch")
    with path.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != SOURCES[t][1]:
            raise ValueError(f"{t} SHA-256 mismatch")
    return path


def fetch():
    CACHE.mkdir(parents=True, exist_ok=True)
    for t, (url, _) in SOURCES.items():
        dest = CACHE/t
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


def _read(file, name, **kwargs):
    with ZipFile(_check(file)) as archive:
        return pd.read_csv(archive.open(name), **kwargs)


def _roundct(j):
    cols = ("ct_score t_score ct_health t_health ct_armor t_armor ct_money t_money "
            "ct_helmets t_helmets ct_defuse_kits ct_players_alive t_players_alive").split()
    d = _read("csgo.zip", "csgo_round_snapshots.csv",
              usecols=cols+["map", "time_left", "bomb_planted", "round_winner"])
    d = d.loc[d.time_left.between(54, 55) & ~d.bomb_planted
              & d.ct_players_alive.gt(0) & d.t_players_alive.gt(0)]
    _require(set(d.round_winner) == {"CT", "T"})
    val = ("de_dust2", "de_mirage", "de_nuke")[j]
    role = np.select([d["map"].eq("de_inferno"), d["map"].eq(val)], [2, 1], 0)
    return d[cols].to_numpy(), d.round_winner.eq("CT").to_numpy(), role


def _appfee(j):
    d = _read("play.zip", "googleplaystore.csv")
    d = d.loc[d.Type.isin(["Free", "Paid"]) & d.Category.isin(_APP)
              & d.Rating.notna() & d.Size.str.endswith(("M", "k"))].copy()
    d["title"] = d.App.str.strip().str.casefold()
    d = d.drop_duplicates("title")
    size = d.Size.str[:-1].astype(float)*np.where(d.Size.str.endswith("M"), 1024, 1)
    installs = d.Installs.str.replace(r"[,+]", "", regex=True).astype(float)
    # Avoid locale-dependent parsing of English month names.
    months = "January February March April May June July August September October November December"
    parts = d["Last Updated"].str.replace(",", "", regex=False).str.split(expand=True)
    recent = pd.to_datetime(dict(year=parts[2], day=parts[1],
                                 month=parts[0].map(dict(zip(months.split(), range(1, 13))))))
    x = np.column_stack((d.Rating, d.Reviews.astype(float), size, installs,
                         (recent-pd.Timestamp("2000-01-01")).dt.days,
                         *(d.Category.eq(s) for s in _APP)))
    return x, d.Type.eq("Paid").to_numpy(), None


def _cartday(j):
    d = _read("retail.zip", "events.csv", usecols=["timestamp", "event", "itemid"])
    d["time"] = pd.to_datetime(d.timestamp, unit="ms")
    baskets = d.loc[d.event.eq("addtocart")].groupby("itemid").time.min().rename("first")
    ref = d.join(baskets, on="itemid", how="inner")
    gap = (ref.time-ref["first"]).dt.total_seconds()
    view = ref.event.eq("view")
    sale = ref.event.eq("transaction")
    day = 86400
    tmp = pd.DataFrame(dict(item=ref.itemid, hour=view & gap.ge(-3600) & gap.lt(0),
                            views=view & gap.ge(-day) & gap.lt(0),
                            history=view & gap.ge(-3*day) & gap.lt(-day),
                            past=sale & gap.ge(-3*day) & gap.lt(0),
                            now=sale & gap.eq(0), target=sale & gap.gt(0) & gap.le(day)))
    counts = tmp.groupby("item").sum().reindex(baskets.index)
    b = pd.to_datetime(["2015-05-04", ("2015-07-14", "2015-07-07", "2015-06-30")[j],
                        "2015-08-15", "2015-09-18"])
    role = np.searchsorted(b.values, baskets, side="right")-1
    r = np.clip(role, 0, 2)
    ok = ((baskets-pd.Timedelta(days=3) >= b.take(r))
          & (baskets+pd.Timedelta(days=1) < b.take(r+1)) & counts.now.eq(0))
    role[~ok.to_numpy()] = -1
    x = np.column_stack((baskets.dt.month, baskets.dt.day, baskets.dt.day_of_week,
                         baskets.dt.hour, baskets.dt.minute, counts.hour, counts.views,
                         counts.history, counts.past))
    return x, counts.target.gt(0).to_numpy(), role


def _aflhalf(j):
    d = pd.concat([pd.read_csv(_check(f"afl{y}.csv")) for y in range(2005, 2025)],
                  ignore_index=True)
    stats = [f"team_{i}_{q}_{s}" for q in ("q1", "q2", "final") for i in (1, 2)
             for s in ("goals", "behinds")]
    d = d.dropna(subset=stats)
    _require(not d.duplicated(["date", "venue"]).any())
    date = pd.to_datetime(d.date, format="%Y-%m-%d %H:%M")
    _require(d.year.eq(date.dt.year).all())
    final = d[stats[8:]].to_numpy() @ np.array([6, 1, -6, -1])
    x = np.column_stack((d.year, date.dt.month, date.dt.day, d[stats[:8]]))
    return x, final > 0, _phase(d.year, j, (2018, 2017, 2016), 2021)


def _sungain(j):
    rows = []
    for plant in (1, 2):
        prefix = f"Plant_{plant}_"
        gen = _read("solar.zip", prefix+"Generation_Data.csv")
        fmt = "%d-%m-%Y %H:%M" if plant == 1 else "%Y-%m-%d %H:%M:%S"
        gen["time"] = pd.to_datetime(gen.DATE_TIME, format=fmt)
        _require(gen.SOURCE_KEY.nunique() == 22 and not gen.duplicated(["time", "SOURCE_KEY"]).any())
        power = gen.groupby("time").AC_POWER.agg(["sum", "count"])
        w = _read("solar.zip", prefix+"Weather_Sensor_Data.csv")
        w.index = pd.to_datetime(w.DATE_TIME, format="%Y-%m-%d %H:%M:%S")
        grid = pd.date_range("2020-05-15", "2020-06-18", freq="15min", inclusive="left")
        ac = power["sum"].where(power["count"].eq(22)).reindex(grid)
        z = w[["AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION"]].reindex(grid)
        # One hour ahead within the same day. No night ties or partly measured output.
        valid = ac.gt(0) & ac.shift(-4).notna() & (grid.hour < 23)
        sample = z.assign(ac=ac, prev=ac.shift(), prev_ir=z.IRRADIATION.shift(),
                          site=plant, target=ac.shift(-4).gt(ac))
        rows.append(sample.loc[valid & (grid.hour >= 1)].dropna())
    d = pd.concat(rows)
    t = d.index
    day = (t.normalize()-pd.Timestamp("2020-05-15")).days
    x = np.column_stack((day, t.hour, t.minute, d.drop(columns="target")))
    return x, d.target.to_numpy(), _phase(day, j, (22, 20, 18), 27)


# All 44 exact title intersections with the pre-profile-filter Steam cohort of 249.
# SHA-256 prefixes of stripped, casefolded titles. No previous archive is needed to reproduce.
_STEAM = frozenset((
    "00a1b665aace50f0 08ac817ee746f525 129995b270fe7117 1a1659d0f484090d "
    "1d25ffcf7ed8b816 20a36eb2b1128dba 20ecf8d09f5d28b5 26503f6d1be53af4 "
    "2c05f7dc929cf99f 2d35e81e513a8ab9 2e8bf3d2da109b8b 361c16512647ff7a "
    "3c2d1217379e321e 459bbd5ef03dfa26 4c71bc0f90817454 4e89a4c9544ccc7c "
    "4f36fe0d373b8e0f 4fc7ec607bcb784d 5a632eaaed93ba4d 5c665dd9edcc75e4 "
    "7a01ac37408614bc 8103e5b97be2288d 8f144155243bae2c 8f4765d0324e1d55 "
    "9329d1540fc6ee8e 96d05723ca27294f 9879e306127c13ad 9b08853d80544459 "
    "9b1943d872947c2b a00094274d6d467c a02c77f749611934 a353052043d8e33d "
    "af6bb7c42e409c67 b8f41ba57238aee2 b9267c2cebba0a72 bd29ec3974447137 "
    "c5a87f7eede45c36 d1ad83197d3aa1b6 d205b42275710f0a e27e6cb7b63f0bfc "
    "e403a3a0a5421d71 f45fd7dd653a7218 fa6b5058780b5ac3 fdbcfa0405d22fc2 "
).split())


def _consolejp(j):
    d = _read("vg.zip", "vgsales.csv")
    d = d.loc[d.Platform.isin(_CONSOLE) & d.Year.between(1985, 2014)
              & d.Publisher.notna() & d.Publisher.ne("Unknown")].copy()
    d["title"] = d.Name.str.strip().str.casefold()
    # The source order encodes total sales. Resolve ties solely through X, never through rank.
    names = ["Year", "Platform", "Genre", "Publisher"]
    _require(not d.duplicated(["title"]+names).any())
    d = d.sort_values(["title"]+names).drop_duplicates("title")
    key = d.title.map(lambda z: sha256(z.encode()).hexdigest()[:16])
    _require(key.is_unique and key.isin(_STEAM).sum() == 44)
    d = d.loc[~key.isin(_STEAM)]
    _require(d.Genre.isin(_GENRE).all() and d.JP_Sales.notna().all())
    x = np.column_stack((d.Year, *(d.Platform.eq(s) for s in _CONSOLE),
                         *(d.Genre.eq(s) for s in _GENRE),
                         *(d.Publisher.eq(s) for s in _PUBLISHER)))
    return x, d.JP_Sales.gt(0).to_numpy(), _phase(d.Year, j, (2008, 2007, 2006), 2010)


_ELEMENTS = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge "
             "As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd "
             "Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra "
             "Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr").split()
_Z = {name: i for i, name in enumerate(_ELEMENTS, 1)}


def _composition(formula):
    tokens = re.findall(r"[A-Z][a-z]?|\(|\)|[0-9]+(?:\.[0-9]+)?", formula)
    _require("".join(tokens) == formula)
    stack = [{}]
    i = 0
    while i < len(tokens):
        symbol = tokens[i]
        i += 1
        if symbol == "(":
            stack.append({})
            continue
        if symbol == ")":
            _require(len(stack) > 1 and stack[-1])
            block = stack.pop()
        else:
            _require(symbol in _Z)
            block = {_Z[symbol]: 1.}
        mult = 1.
        if i < len(tokens) and tokens[i][0].isdigit():
            mult = float(tokens[i])
            i += 1
        _require(mult > 0)
        for z, count in block.items():
            stack[-1][z] = stack[-1].get(z, 0.)+count*mult
    _require(len(stack) == 1 and 1 <= len(stack[0]) <= 4)
    return stack[0]


def _matter(name):
    for row in json.loads(_check(name).read_bytes()):
        _require(isinstance(row["answer"], bool))
        values = _composition(row["problem"].split("->")[1].strip())
        yield tuple(sorted(values)), values, row["answer"]


def _materials(j, metal):
    # Exclude entire element systems shared with glass, not only identical formulae.
    omit = {s for s, _, _ in _matter("glass.json")} if metal else set()
    rows, labels, systems = [], [], []
    width = 4 if metal else 3
    for system, mass, label in _matter("metal.json" if metal else "glass.json"):
        if system in omit:
            continue
        _require(len(system) <= width)
        z = np.zeros(width)
        frac = z.copy()
        z[:len(system)] = system
        frac[:len(system)] = [mass[i] for i in system]
        frac /= frac.sum()
        rows.append(np.r_[z, frac])
        labels.append(label)
        systems.append(system)
    keys = sorted(set(systems))
    ids = {s: i for i, s in enumerate(keys)}
    n = len(keys)//5
    shuf = np.random.default_rng(SEED).permutation(len(keys))
    role = np.zeros(len(keys), dtype=np.int64)
    role[shuf[:n]] = 2
    tail = np.random.default_rng([SEED, j+1]).permutation(shuf[n:])
    role[tail[:len(tail)//5]] = 1
    return np.array(rows), np.array(labels), role[[ids[s] for s in systems]]


def _hklead(j):
    races = _read("race.zip", "races.csv",
                  usecols="race_id date venue surface distance race_class sec_time1".split())
    starts = _read("race.zip", "runs.csv", usecols=(
        "race_id position_sec1 behind_sec1 draw declared_weight actual_weight won result").split())
    _require(starts.won.eq(starts.result.eq(1)).all())
    first = starts.loc[starts.position_sec1.eq(1)].drop(columns="behind_sec1")
    second = starts.loc[starts.position_sec1.eq(2), ["race_id", "behind_sec1"]]
    d = races.merge(first, validate="1:1").merge(second, validate="1:1").dropna()
    _require(set(d.venue) == {"ST", "HV"} and d.race_class.isin(_CLASS).all())
    year = pd.to_datetime(d.date).dt.year
    x = np.column_stack((d.venue.eq("ST"), d.surface, d.distance, d.sec_time1,
                         d.behind_sec1, d.draw, d.declared_weight, d.actual_weight,
                         *(d.race_class.eq(k) for k in _CLASS)))
    return x, d.won.to_numpy(), _phase(year, j, (2003, 2002, 2001), 2004)


_BUILDERS = dict(zip(TASKS, (_roundct, _appfee, _cartday, _aflhalf, _sungain, _consolejp,
                             lambda j: _materials(j, False), lambda j: _materials(j, True),
                             _hklead), strict=True))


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
    x, y, role = _BUILDERS[task](j)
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
        if task == "roundct":
            ids = np.sort(np.unique(key, return_index=True)[1])
            x, y, role, key = x[ids], y[ids], role[ids], key[ids]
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
