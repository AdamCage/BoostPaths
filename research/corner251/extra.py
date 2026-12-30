"""Eleven public collections for study 251. Network use requires --fetch."""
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


CACHE = Path(__file__).resolve().parents[2] / "outputs/corner251/extra"
SEED = 251011
_K = "https://www.kaggle.com/api/v1/datasets/download/"
SOURCES = {
    "wine.zip": (_K+"zynicide/wine-reviews/winemag-data-130k-v2.csv",
                    "2dd7b6f4f19042c9d508d036e805e08b5d305b3a62a30f8feac94a24ade4e5c9"),
    "netflix.zip": (_K+"shivamb/netflix-shows",
                    "1e5477bbbe868845be3b852d80eec2f1da6570340860668549a6dd5da0b00054"),
    "craft.zip": (_K+"nickhould/craft-cans",
                    "abbf3682f3a2cc278f9bb0899b2d7fd0f2cc14a5d84cc951823b9a213f06e1ca"),
    "courses.zip": (_K+"andrewmvd/udemy-courses",
                    "b58d147e19e9af650940faf1784978713393611d6aec7a7527f21370981aaa99"),
    "king.zip": (_K+"harlfoxem/housesalesprediction",
                    "1fdffaeec5e7656f6c09e29d9daa7e2157479c5f8e3a761758b4bfa43c773202"),
    "bake.zip": (_K+"sulmansarwar/transactions-from-a-bakery",
                    "7fefc30524c67dcdca1bdd4b14418cb97be10839336bbe94c07bb31d76799083"),
    "fashion2.zip": (_K+"paramaggarwal/fashion-product-images-small/styles.csv",
                    "7e1cfe6dfb6668feef4b0d300633d9a95ea90ab962bc03a2bb894a6342dcf8b8"),
    "cars.zip": (_K+"adityadesai13/used-car-dataset-ford-and-mercedes",
                    "1f1b849d2bf44d084cbc1306477cfec878d7b713dc38db93dcffbea86f9371f5"),
    "rain.zip": (_K+"rtatman/did-it-rain-in-seattle-19482017",
                    "2ad6246ef3c4407f33827a02ca39eb89d14be077f3f61a63d0d8d62ce10883a6"),
    "load.zip": (_K+"robikscube/hourly-energy-consumption/PJME_hourly.csv",
                    "d8d7222c9325207a151078cf13c56f7d28d87adcc2b48178ece6fc553ccbf932"),
    "air.zip": (_K+"rohanrao/air-quality-data-in-india/city_day.csv",
                    "7467bca37778cb7e3cd377b73aac81ce1ab41b5d8d9d2b647dffea51f0a8bed9"),
}
TASKS = ("we90", "tvtype", "craftipa", "coursefee", "kcellar", "breadcup", "casual",
         "manualuk", "seatac", "pjpeak", "indair")
_WINES = ("US", "France", "Italy", "Spain", "Portugal", "Chile", "Argentina", "Austria",
          "Australia", "Germany", "New Zealand", "South Africa")
_GRAPES = ("Pinot Noir", "Chardonnay", "Cabernet Sauvignon", "Red Blend",
           "Bordeaux-style Red Blend", "Riesling", "Sauvignon Blanc", "Syrah", "Rosé",
           "Merlot", "Nebbiolo", "Zinfandel", "Sangiovese", "Malbec", "Portuguese Red",
           "White Blend", "Sparkling Blend", "Tempranillo")
_TV = ("TV-MA", "TV-14", "TV-PG", "TV-Y7", "TV-Y", "TV-G", "TV-Y7-FV")
_COUNTRIES = ("United States", "India", "United Kingdom", "Canada", "Japan", "France",
              "South Korea", "Mexico", "Spain", "Germany", "China", "Australia", "Brazil")
_STATES = ("AK AL AR AZ CA CO CT DC DE FL GA HI IA ID IL IN KS KY LA MA MD ME MI MN MO MS MT "
           "NC ND NE NH NJ NM NV NY OH OK OR PA RI SC TN TX UT VA VT WA WI WV WY").split()
_SUBJECTS = ("Business Finance", "Graphic Design", "Musical Instruments", "Web Development")
_LEVELS = ("All Levels", "Beginner Level", "Intermediate Level", "Expert Level")
_SEASONS = ("Winter", "Spring", "Summer", "Fall")
_COLORS = ("Black", "Blue", "Brown", "Green", "Grey", "Navy Blue", "Orange", "Pink",
           "Purple", "Red", "White", "Yellow", "Silver", "Beige", "Gold", "Maroon",
           "Olive", "Multi", "Cream", "Steel", "Charcoal", "Peach", "Off White", "Skin",
           "Lavender", "Grey Melange", "Khaki", "Magenta", "Teal", "Tan", "Mustard",
           "Bronze", "Copper", "Turquoise Blue", "Rust", "Burgundy")
_CLOTH = ("Topwear", "Shoes", "Bottomwear", "Bags", "Watches", "Innerwear", "Eyewear",
          "Jewellery", "Dress", "Sandal", "Wallets", "Flip Flops", "Belts", "Socks")
_FOOD = ("Bread", "Tea", "Cake", "Pastry", "Sandwich", "Medialuna", "Hot chocolate",
         "Cookies", "Brownie", "Farm House", "Muffin", "Juice", "Soup", "Toast")
_CITIES = ("Ahmedabad Aizawl Amaravati Amritsar Bengaluru Bhopal Brajrajnagar Chandigarh "
           "Chennai Coimbatore Delhi Gurugram Guwahati Hyderabad Jaipur Jorapokhar "
           "Kochi Kolkata Lucknow Mumbai Patna Shillong Talcher Thiruvananthapuram Visakhapatnam").split()


def _fields(n, *books):
    return tuple(range(n))+tuple(i for i, book in enumerate(books, n) for _ in book)


FIELD_GROUPS = {
    "we90": _fields(2, _WINES, _GRAPES),
    "tvtype": _fields(4, _TV, _COUNTRIES),
    "craftipa": _fields(3, _STATES),
    "coursefee": _fields(5, _SUBJECTS, _LEVELS),
    "breadcup": _fields(5, ("other", *_FOOD)),
    "casual": _fields(1, _SEASONS, _COLORS, _CLOTH),
    "indair": _fields(9, _CITIES),
}


def _check(t, path=None):
    if path is None:
        path = CACHE/t
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing. Run python -m research.corner251.extra --fetch")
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



def _dummy(series, labels):
    return [series.eq(k).to_numpy() for k in labels]


def _randomize(d):
    return d.iloc[np.random.default_rng(SEED).permutation(len(d))]


def _we90(j):
    d = _read("wine.zip", "winemag-data-130k-v2.csv",
              usecols=["country", "price", "points", "title", "variety", "winery"]).dropna()
    d["vintage"] = pd.to_numeric(d.title.str.extract(r"\b(20[01]\d)\b", expand=False))
    d = d.loc[d.vintage.between(2000, 2016) & d.price.gt(0)].copy()
    d["firm"] = d.winery.str.strip().str.casefold()
    d["title"] = d.title.str.strip().str.casefold()
    d = _randomize(d).drop_duplicates("title").drop_duplicates("firm")
    x = np.column_stack((d.vintage, d.price, *_dummy(d.country, _WINES), *_dummy(d.variety, _GRAPES)))
    return x, d.points.ge(90).to_numpy(), None


def _tvtype(j):
    d = _read("netflix.zip", "netflix_titles.csv",
              usecols="title type date_added release_year rating country".split()).dropna()
    d = d[d.rating.isin(_TV)].copy()
    _require(set(d.type) == {"TV Show", "Movie"})
    months = "January February March April May June July August September October November December"
    a = d.date_added.str.replace(",", "", regex=False).str.split(expand=True)
    date = pd.to_datetime(dict(year=a[2], month=a[0].map(dict(zip(months.split(), range(1, 13)))),
                               day=a[1]))
    d["added"] = date
    d["title"] = d.title.str.strip().str.casefold()
    d = d.sort_values("added", kind="stable").drop_duplicates("title")
    country = d.country.str.split(",").str[0].str.strip()
    x = np.column_stack((d.added.dt.year, d.added.dt.month, d.added.dt.day, d.release_year,
                         *_dummy(d.rating, _TV), *_dummy(country, _COUNTRIES)))
    ym = d.added.dt.year*100+d.added.dt.month
    return x, d.type.eq("TV Show").to_numpy(), _phase(ym, j, (202007, 202001, 201907), 202101)


def _craftipa(j):
    breweries = _read("craft.zip", "breweries.csv", index_col=0)
    d = _read("craft.zip", "beers.csv").dropna(subset=["style", "abv", "ibu", "ounces"])
    d = d.join(breweries[["state", "name"]].rename(columns={"name": "brewery"}),
               on="brewery_id", validate="m:1")
    d = _randomize(d)
    states = d.state.str.strip()
    _require(states.isin(_STATES).all() and d.brewery.notna().all())
    groups = d.brewery.str.casefold().str.strip()
    firms = sorted(set(groups))
    order = np.random.default_rng(SEED).permutation(len(firms))
    n = len(firms)//5
    split = np.zeros(len(firms), dtype=np.int64)
    split[order[:n]] = 2
    valid = np.random.default_rng([SEED, j+1]).permutation(order[n:])
    split[valid[:len(valid)//5]] = 1
    role = split[np.searchsorted(firms, groups)]
    x = np.column_stack((d.abv, d.ibu, d.ounces, *_dummy(states, _STATES)))
    return x, d["style"].str.contains(r"\bIPA\b").to_numpy(), role


def _coursefee(j):
    d = _read("courses.zip", "udemy_courses.csv")
    d["when"] = pd.to_datetime(d.published_timestamp, utc=True)
    d["title"] = d.course_title.str.strip().str.casefold()
    d = d.sort_values("when", kind="stable").drop_duplicates("course_id").drop_duplicates("title")
    _require(d.subject.isin(_SUBJECTS).all() and d.level.isin(_LEVELS).all()
             and set(d.is_paid) == {True, False})
    t = d.when.dt
    x = np.column_stack((t.year, t.month, t.day, d.content_duration, d.num_lectures,
                         *_dummy(d.subject, _SUBJECTS), *_dummy(d.level, _LEVELS)))
    return x, d.is_paid.to_numpy(), _phase(t.year*100+t.month, j, (201607, 201604, 201601), 201701)


def _kcellar(j):
    attrs = "bedrooms bathrooms sqft_lot floors waterfront view condition grade yr_built".split()
    d = _read("king.zip", "kc_house_data.csv", usecols=attrs+["id", "date", "sqft_basement"])
    d = d.sort_values("date", kind="stable").drop_duplicates("id")
    d["time"] = pd.to_datetime(d.date.str[:8], format="%Y%m%d")
    d = d.loc[d.yr_built.le(d.time.dt.year) & d.bedrooms.between(1, 15) & d.sqft_lot.gt(0)]
    date = d.time.dt
    x = np.column_stack((date.year, date.month, date.day, d[attrs]))
    role = _phase(date.year*100+date.month, j, (201501, 201412, 201411), 201503)
    return x, d.sqft_basement.gt(0).to_numpy(), role


def _breadcup(j):
    d = _read("bake.zip", "BreadBasket_DMS.csv")
    g = d.groupby("Transaction")
    _require(g.Time.nunique().max() == 1 and g.Date.nunique().max() == 1)
    words = pd.crosstab(d.Transaction, d.Item)
    dt = pd.to_datetime(g.Date.first()+" "+g.Time.first())
    _require(dt.index.equals(words.index))
    other = words.drop(columns=["Coffee", "NONE"])
    date = dt.dt
    x = np.column_stack((date.month, date.day, date.day_of_week, date.hour, date.minute,
                         other.drop(columns=list(_FOOD)).sum(axis=1), other[list(_FOOD)]))
    role = _phase(date.year*10000+date.month*100+date.day, j, (20170201, 20170115, 20170101), 20170301)
    role[other.sum(axis=1).eq(0).to_numpy()] = -1
    return x, words.Coffee.gt(0).to_numpy(), role


def _casual(j):
    d = _read("fashion2.zip", "styles.csv", on_bad_lines="skip")
    d = d[d.subCategory.isin(_CLOTH) & d.season.isin(_SEASONS) & d.year.between(2010, 2018)]
    d = d.dropna(subset=["productDisplayName", "baseColour", "usage"]).copy()
    d["title"] = d.productDisplayName.str.strip().str.casefold()
    d = _randomize(d.sort_values(["year", "id"]).drop_duplicates("title"))
    x = np.column_stack((d.year, *_dummy(d.season, _SEASONS), *_dummy(d.baseColour, _COLORS),
                         *_dummy(d.subCategory, _CLOTH)))
    return x, d.usage.eq("Casual").to_numpy(), _phase(d.year, j, (2014, 2013, 2012), 2016)


def _manualuk(j):
    parts = []
    for i, name in enumerate(("audi", "ford", "bmw", "vw", "toyota", "skoda")):
        d = _read("cars.zip", name+".csv")
        d = d.loc[d.year.between(2000, 2020) & d.engineSize.gt(0) & d.price.gt(0)
                  & d.transmission.isin(["Manual", "Automatic", "Semi-Auto"])
                  & d.fuelType.isin(["Diesel", "Petrol"])].copy()
        d["make"] = i
        parts.append(_randomize(d).iloc[:5000])
    d = _randomize(pd.concat(parts, ignore_index=True))
    x = np.column_stack((d.year, d.mileage, d.engineSize, d.price, d.fuelType.eq("Diesel")))
    role = np.select([d.make.eq(3), d.make.eq(j)], [2, 1], 0)
    return x, d.transmission.eq("Manual").to_numpy(), role


def _seatac(j):
    d = _read("rain.zip", "seattleWeather_1948-2017.csv")
    date = pd.to_datetime(d.DATE)
    _require(date.diff().dropna().eq(pd.Timedelta(days=1)).all())
    phase = _phase(date.dt.year, j, (1996, 1993, 1990), 2004)
    x = np.column_stack((date.dt.year, date.dt.month, date.dt.day, d.TMIN, d.TMAX,
                         d.PRCP, d.PRCP.shift(), d.PRCP.shift(2), d.PRCP.shift(3)))
    label = d.RAIN.shift(-1)
    role = pd.Series(phase)
    valid = role.shift(3).eq(role.shift(-1)) & label.notna() & np.isfinite(x).all(axis=1)
    phase[~valid.to_numpy()] = -1
    return x, label.eq(True).to_numpy(), phase


def _pjpeak(j):
    d = _read("load.zip", "PJME_hourly.csv")
    t = pd.to_datetime(d.Datetime)
    hourly = d.PJME_MW.groupby(t).agg(["count", "first"])
    regular = hourly["first"].where(hourly["count"].eq(1)).asfreq("h")
    daily = regular.groupby(regular.index.normalize()).agg(["count", "min", "mean", "max"])
    complete = daily.where(daily["count"].eq(24))
    dt = daily.index
    role = _phase(dt.year, j, (2013, 2012, 2011), 2015)
    peak = complete["max"]
    x = np.column_stack((dt.year, dt.month, dt.day, dt.day_of_week,
                         complete["min"], complete["mean"], peak, peak.shift(), peak.shift(7)))
    labels = peak.shift(-1)
    parts = pd.Series(role, index=dt)
    ok = parts.shift(7).eq(parts.shift(-1)) & np.isfinite(x).all(axis=1) & labels.notna()
    role[~ok.to_numpy()] = -1
    return x, labels.gt(peak).to_numpy(), role


def _indair(j):
    d = _read("air.zip", "city_day.csv").sort_values(["City", "Date"])
    _require(not d.duplicated(["City", "Date"]).any())
    when = pd.to_datetime(d.Date)
    role = _phase(when.dt.year*100+when.dt.month, j, (201904, 201901, 201810), 201910)
    phase = pd.Series(role, index=d.index)
    labels = d.AQI_Bucket.shift(-1)
    x = np.column_stack((when.dt.year, when.dt.month, when.dt.day,
                         d[["PM2.5", "NO2", "CO", "SO2", "O3", "AQI"]], *_dummy(d.City, _CITIES)))
    keep = (when.shift(-1).sub(when).eq(pd.Timedelta(days=1)) & d.City.eq(d.City.shift(-1))
            & phase.eq(phase.shift(-1)) & labels.notna() & np.isfinite(x).all(axis=1))
    _require(d.City.loc[keep].isin(_CITIES).all())
    role[~keep.to_numpy()] = -1
    return x, labels.isin(["Moderate", "Poor", "Very Poor", "Severe"]).to_numpy(), role


_BUILDERS = dict(zip(TASKS, (_we90, _tvtype, _craftipa, _coursefee, _kcellar, _breadcup,
                             _casual, _manualuk, _seatac, _pjpeak, _indair), strict=True))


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
    if role is None or task in ("craftipa", "manualuk", "casual"):
        # Source independent seeded order resolves equal profiles before consulting y.
        ids = np.sort(np.unique(key, return_index=True)[1])
        x, y, key = x[ids], y[ids], key[ids]
        role = _random(y, j) if role is None else role[ids]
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
