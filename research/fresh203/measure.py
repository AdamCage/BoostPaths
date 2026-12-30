"""Fresh observational tasks for 203. Only archived measurements and team scores."""
import csv
from hashlib import sha256
from io import BytesIO, TextIOWrapper
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd


CACHE = Path("outputs/fresh203/measure/v1")
TASKS = ("heliodisk", "daylength", "tidalres", "snowgain", "turbidity",
         "nosun", "fifth", "defend")
SOURCES = {
    "sun.csv": (
        "https://www.sidc.be/SILSO/DATA/SN_d_hem_V2.0.csv",
        "b24030ff77000bcccf870f067d17d8a5e0887aad08a2d66a1d5799d8f8d9a23a"),
    "ier.csv": (
        "https://datacenter.iers.org/products/eop/long-term/c04_20/csv/eopc04_20.1962-now.csv",
        "bacc6c7b0106a9f230c352652114abd5e2d8012c7f98d379cd67d48c28d8e4d8"),
    "tide.csv": (
        "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?product=hourly_height&application=BoostPaths&begin_date=20230101&end_date=20231231&datum=MSL&station=9414290&time_zone=gmt&units=metric&format=csv",
        "abe6bf25e6e5c9213c172e5f2876194444f25f63baa5ce95dece0d6daf4ac793"),
    "pred.csv": (
        "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?product=predictions&application=BoostPaths&begin_date=20230101&end_date=20231231&datum=MSL&station=9414290&time_zone=gmt&units=metric&interval=h&format=csv",
        "6814ddea1abd95a32d9719f37c2792c87183f434dbeb3eb546bf03ee8c0642c6"),
    "air_pressure.csv": (
        "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?product=air_pressure&application=BoostPaths&begin_date=20230101&end_date=20231231&interval=h&station=9414290&time_zone=gmt&units=metric&format=csv",
        "e76d6e5f26a2f99b20e6f31da02f1b349d25e0f0516b2661a0d4833550f6dce6"),
    "air_temperature.csv": (
        "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?product=air_temperature&application=BoostPaths&begin_date=20230101&end_date=20231231&interval=h&station=9414290&time_zone=gmt&units=metric&format=csv",
        "0aa0764650ff9cf568197286446c40dda7767bfd9b05f00594251e4198782d66"),
    "water_temperature.csv": (
        "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?product=water_temperature&application=BoostPaths&begin_date=20230101&end_date=20231231&interval=h&station=9414290&time_zone=gmt&units=metric&format=csv",
        "ef99a4fabd2532302e013c5556c1ba452e01b83dbe12608ee47c49f559e38838"),
    "wind.csv": (
        "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?product=wind&application=BoostPaths&begin_date=20230101&end_date=20231231&interval=h&station=9414290&time_zone=gmt&units=metric&format=csv",
        "846ad28bb2918fc90a6a61a26896a0b2a4e0ef4ac86ff16b510898aa0be88958"),
    "snow663.csv": (
        "https://wcc.sc.egov.usda.gov/reportGenerator/view_csv/customSingleStationReport/daily/663:co:SNTL/2000-01-01,2024-12-31/WTEQ::value,SNWD::value,PREC::value,TMAX::value,TMIN::value,TAVG::value,TOBS::value",
        "a4358cff34ba1ab89518d011d342b7422a152b3e77eb5832d464845fc9843aa1"),
    "river.txt": (
        "https://waterservices.usgs.gov/nwis/dv/?format=rdb&sites=14211720&startDT=2000-01-01&endDT=2024-12-31&parameterCd=00010,00060,00065,00095,63680,00300&siteStatus=all",
        "a90bfdf5b92cb521841e38fc21ff9e624dd977cb6deb475b75f24cd9fae996aa"),
    "vienna.csv": (
        "https://dataset.api.hub.geosphere.at/v1/station/historical/klima-v2-1d?parameters=tlmin,tlmax,tl_mittel,rf_mittel,p_mittel,dampf_mittel,ffx,so_h,rr&station_ids=105&start=2000-01-01&end=2024-12-31&output_format=csv",
        "2fc868fb0e88fe11a5c7460c519131fe867032b2d106945c9dead385c0d478fc"),
    "retro19.zip": (
        "https://www.retrosheet.org/gamelogs/gl2010_19.zip",
        "26c2fb3b8dc33b6905523fd338488bece95eaffc719eb94dab8539c0cb9b3244"),
    "cricket.zip": (
        "https://cricsheet.org/downloads/ipl_csv2.zip",
        "45f14a0a9d69087bd5515132b5cc6a9c9575c6a2fda3d22463743940e3634884"),
}


def _matches(archive):
    for name in sorted(archive.namelist()):
        if not name.endswith("_info.csv"):
            continue
        with archive.open(name) as part:
            info = {r[1]: r[2] for r in csv.reader(TextIOWrapper(part, encoding="utf-8"))
                    if len(r) >= 3 and r[0] == "info" and r[1] in ("date", "winner", "overs")}
        if "2008" <= info["date"][:4] <= "2025":
            yield name, name.replace("_info", ""), info


def _fingerprint(name, raw):
    """Keep immutable slices of rolling sources. Reject revisions to their history."""
    if name == "retro19.zip":
        with ZipFile(BytesIO(raw)) as archive:
            parts = [archive.read(f"gl{year}.txt") for year in range(2016, 2020)]
        return sha256(b"\0".join(parts)).hexdigest()
    if name == "cricket.zip":
        digest = sha256()
        with ZipFile(BytesIO(raw)) as archive:
            for meta, detail, _ in _matches(archive):
                for part in (meta, detail):
                    digest.update(part.encode() + b"\0" + archive.read(part) + b"\0")
        return digest.hexdigest()
    if name in ("sun.csv", "ier.csv", "snow663.csv", "river.txt"):
        lines = raw.splitlines()
        if name == "sun.csv":
            lines = [r for r in lines if b"2016" <= r[:4] <= b"2024"]
        elif name == "ier.csv":
            lines = lines[:1] + [r for r in lines[1:] if b"1995" <= r.split(b";")[1] <= b"2024"]
        else:
            lines = [r for r in lines if not r.startswith(b"#")]
        raw = b"\n".join(lines)
    return sha256(raw).hexdigest()


def _read(name):
    url, expected = SOURCES[name]
    path = CACHE / name
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(url, timeout=100) as response:
            raw = response.read()
    if _fingerprint(name, raw) != expected:
        raise ValueError(f"{name} SHA-256 mismatch. Restore the original snapshot from v1.")
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=CACHE, delete=False) as temp:
            temp.write(raw)
        Path(temp.name).replace(path)
    return BytesIO(raw)


def _events(x, y, day, val_start, test_start, lead=0):
    """Partition by dates and reject events whose outcome crosses a boundary."""
    dt = np.asarray(day, dtype="datetime64[h]")
    split = np.asarray([val_start, test_start], dtype="datetime64[h]")
    fold = np.searchsorted(split, dt, side="right")
    later = np.searchsorted(split, dt + np.timedelta64(lead, "h"), side="right")
    if np.isnat(dt).any() or np.any(dt[1:] < dt[:-1]):
        raise ValueError("Invalid event order")
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x).all(axis=1) & np.isfinite(y) & (fold == later)
    # Exact profile ties are resolved by time and source order only.
    ix = np.flatnonzero(ok)
    ix = ix[np.sort(np.unique(x[ix], axis=0, return_index=True)[1])]
    return x[ix], (y[ix] > 0).astype(np.int64), fold[ix], dt[ix]


def _daily(frame, cols, response, lead, val, test):
    if not frame.index.equals(pd.date_range(frame.index[0], frame.index[-1], freq="D")):
        raise ValueError("Dates must form a continuous daily series")
    return _events(frame[cols], response, frame.index, val, test, lead*24)


def _solar():
    a = pd.read_csv(_read("sun.csv"), sep=";", header=None)
    a = a.loc[a[0].between(2016, 2024)].copy()
    a.index = pd.to_datetime(dict(year=a[0], month=a[1], day=a[2]))
    if not a[13].eq(1).all():
        raise ValueError("Provisional sunspot reports")
    # Omit the two reconstructed hemispheric dispersions.
    cols = [5, 6, 7, 10, 11, 12]
    a[cols] = a[cols].mask(a[cols] < 0)
    return _daily(a, cols, (a[5]-a[6]).shift(-7), 7, "2021-10-01", "2023-04-01")


def _rotation():
    a = pd.read_csv(_read("ier.csv"), sep=";")
    a = a.loc[a.Year.between(1995, 2024)].copy()
    a.index = pd.to_datetime(dict(year=a.Year, month=a.Month, day=a.Day))
    cols = ["x_pole", "y_pole", "x_rate", "y_rate", "UT1-UTC", "LOD", "dX", "dY"]
    return _daily(a, cols, a.LOD.shift(-28), 28, "2014-01-01", "2019-01-01")


def _tidal():
    values = []
    for name in ("tide", "pred", "air_pressure", "air_temperature", "water_temperature", "wind"):
        a = pd.read_csv(_read(name+".csv"), skipinitialspace=True, index_col=0)
        a.index = pd.to_datetime(a.index)
        if not a.index.equals(pd.date_range("2023-01-01", periods=8760, freq="h")):
            raise ValueError("Unexpected tide timestamps")
        if name == "tide":
            a.loc[a.I != 0, "Water Level"] = np.nan
        values.append(a[["Speed", "Direction", "Gust"]] if name == "wind" else a.iloc[:, :1])
    z = pd.concat(values, axis=1).apply(pd.to_numeric, errors="coerce")
    return _events(z, (z["Water Level"]-z.Prediction).shift(-6), z.index,
                   "2023-08-22", "2023-10-20", 6)


def _snow():
    a = pd.read_csv(_read("snow663.csv"), comment="#", index_col=0, parse_dates=[0])
    swe = a.iloc[:, 0]
    return _daily(a, list(a), swe.shift(-2)-swe.shift(-1), 2, "2018-01-01", "2021-01-01")


def _river():
    a = pd.read_csv(_read("river.txt"), sep="\t", comment="#", dtype=str).iloc[1:].copy()
    a.index = pd.to_datetime(a.datetime)
    cols = ["172771_00010_00001", "172772_00010_00002", "172773_00010_00003",
            "172765_00060_00003", "172759_00095_00001", "172774_00095_00002",
            "172775_00095_00003", "216070_63680_00001", "216072_63680_00002", "216071_63680_00008"]
    for k in cols:
        a[k] = pd.to_numeric(a[k].where(a[k+"_cd"] == "A"), errors="coerce")
    median = a[cols[-1]]
    return _daily(a, cols, median.shift(-1)-median, 1, "2019-01-01", "2022-01-01")


def _vienna():
    a = pd.read_csv(_read("vienna.csv"))
    a.index = pd.to_datetime(a.time, utc=True).dt.tz_localize(None)
    cols = ["tlmin", "tlmax", "tl_mittel", "rf_mittel", "p_mittel", "dampf_mittel", "ffx", "so_h"]
    future = a.so_h.shift(-2)
    return _daily(a, cols, future.eq(0).where(future.notna()), 2, "2016-01-01", "2020-01-01")


def _baseball():
    """Only runs by inning, games played and team scores are needed."""
    rows = []
    with ZipFile(_read("retro19.zip")) as archive:
        for year in range(2016, 2020):
            with archive.open(f"gl{year}.txt") as src:
                for r in csv.reader(TextIOWrapper(src, encoding="latin1")):
                    if int(r[9]) == int(r[10]):
                        continue
                    parts = []
                    for line in r[19:21]:
                        innings = []
                        while line and len(innings) < 5:
                            if line.startswith("("):
                                n, line = line[1:].split(")", 1)
                            else:
                                n, line = line[:1], line[1:]
                            if not n.isdigit():
                                break
                            innings.append(int(n))
                        parts.extend(innings)
                    if len(parts) == 10:
                        rows.append((r[0], [int(r[5]), int(r[8]), *parts], int(r[10])-int(r[9])))
    return _games(rows, "2018-08-01", "2019-05-01")


def _cricket():
    rows = []
    with ZipFile(_read("cricket.zip")) as archive:
        for _, name, info in _matches(archive):
            if "winner" not in info or info["overs"] != "20":
                continue
            with archive.open(name) as fp:
                record = [0]*10
                extras = 0
                first = None
                for r in csv.DictReader(TextIOWrapper(fp, encoding="utf-8")):
                    if r["innings"] != "1":
                        break
                    first = r["batting_team"]
                    ix = int(r["ball"].split(".")[0]) // 2
                    record[ix] += int(r["runs_off_bat"])+int(r["extras"])
                    extras += int(r["extras"])
                if first is not None:
                    rows.append((info["date"].replace("/", ""), record+[extras], first == info["winner"]))
    return _games(rows, "2020-01-01", "2023-01-01")


def _games(rows, valid, test):
    day, x, y = zip(*sorted(rows, key=lambda r: r[0]))
    return _events(x, y, pd.to_datetime(day, format="%Y%m%d"), valid, test)


LOADERS = dict(zip(TASKS, (_solar, _rotation, _tidal, _snow, _river, _vienna, _baseball, _cricket), strict=True))


def load(name):
    if name not in LOADERS:
        raise ValueError(f"Unknown task {name}")
    x, y, fold, _ = LOADERS[name]()
    train, test = fold < 2, fold == 2
    tr, val = (np.flatnonzero(fold == j).astype(np.int64) for j in (0, 1))
    if (not 1000 <= len(x) <= 12000 or not 6 <= x.shape[1] <= 40 or test.sum() < 32
            or any(len(np.unique(y[fold == j])) != 2 for j in range(3))
            or np.any(np.ptp(x[tr], axis=0) == 0)):
        raise ValueError(f"Invalid panel dimensions or labels for {name}")
    return x[train], y[train], x[test], y[test], tr, val, np.arange(x.shape[1], dtype=np.int64)
