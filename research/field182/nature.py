"""Eight field collections for 182. No model selection or fitting."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from ssl import SSLCertVerificationError
import subprocess
import tempfile
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd


CACHE = Path("outputs/field182/nature/v1")
SEED = 182011
SOURCES = {
    "stars.txt": (
        "https://ogle.astrouw.edu.pl/ogle/ogle3/OIII-CVS/lmc/rrlyr/ident.dat",
        "16adf6de656db093252c9c1fe253d367148e5a5ed7326e6ff5e927e1b833d043"),
    "rrab.txt": (
        "https://ogle.astrouw.edu.pl/ogle/ogle3/OIII-CVS/lmc/rrlyr/RRab.dat",
        "836dcfbe84d55e85e7d90e28e928931654542841c4d6fd42ea4b1a914ae3dddc"),
    "rrc.txt": (
        "https://ogle.astrouw.edu.pl/ogle/ogle3/OIII-CVS/lmc/rrlyr/RRc.dat",
        "e30a658e24e262a7dfbc73c6b86db87995a50a77e0eb0ec12f6c629f65f10141"),
    "coral.csv": (
        "https://datadocs.bco-dmo.org/file/B11vA82u7y2Owp/global_bleaching_environmental.csv",
        "78cc014b1e7887f26f4c44a40d4d9213212f3c6217541c6a1b69e723b61bfacb"),
    "aero.zip": (
        "https://aqs.epa.gov/aqsweb/airdata/daily_44201_2023.zip",
        "511cff78de12318301399bb8614a774145cb0f95fb9c522bd405acd82e114bbd"),
    "wgms.zip": (
        "https://wgms.ch/downloads/DOI-WGMS-FoG-2025-02b.zip",
        "f613704a65da15e25418062058f700a59f36acd13bcbc1bc873a7cf1569787d0"),
    "ice.csv": (
        "https://noaadata.apps.nsidc.org/NOAA/G02135/north/daily/data/N_seaice_extent_daily_v4.0.csv",
        "7a284fb1f2a86322ceebb29f5c4c49fb36652f6161b9b4a578ee2f6ac671da87"),
    "ber.csv": (
        "https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn/ber/ogd-smn_ber_d_historical.csv",
        "1c2954a462e7f677ba09ea4297707e253786b2837dfe5b98f4be9e2a1921abd8"),
    "gfz.txt": (
        "https://kp.gfz.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt",
        "1b69b8837d042cd1135472bae5fadab3fae77761d830a9dbd3ca0a579d508ce3"),
    "thames.json2": (
        "https://nrfaapps.ceh.ac.uk/nrfa/ws/time-series?station=39001&data-type=gdf&format=json-object",
        "53398cac82804aab7ccf9bac90641f5fbf41eb85ae6edb67989e9f9584dd7b42"),
    "thames2.json2": (
        "https://nrfaapps.ceh.ac.uk/nrfa/ws/time-series?station=39046&data-type=gdf&format=json-object",
        "e88dec7e4336e4ed83cade415eea773fa262b2edbae1f13c914cb5409e0d853d"),
    "rain.json2": (
        "https://nrfaapps.ceh.ac.uk/nrfa/ws/time-series?station=39001&data-type=cdr&format=json-object",
        "6b9ae5d890a83ee92684ccaeeae4d1af8151a10090858226f35a657ea751947f"),
}

WINDOWS = {
    "ice.csv": "7ce3b142e7a273b185d80be53c914d99f170db9f09a6dfccdc9bbeecaa86f59d",
    "ber.csv": "25a7d91158817632d779c84b35f0110391f4182eb99ee10e8e1f088966fa61d4",
    "gfz.txt": "6ce4c7c089111af097788dbfdf34a3dec2061b6efd85a7f0763f795e371f26a0",
    "thames.json2": "783b0db60bd89f3e07f8d47352562e52d271d0c4340144b00dfaec74193cf17b",
    "thames2.json2": "bdd5cd34875c086e38c361b43ad45a5e9b63109c400a6afad58d920abea8239c",
    "rain.json2": "a9f31afa845efc4ade1f68a1286251cefd08e6c85eccee4f47ed2f902067a1ef",
}


def _window(name, raw):
    """Fingerprint only fixed observations for feeds that append or stamp responses."""
    if name.endswith(".json2"):
        z = json.loads(raw)
        s = z["data-stream"]
        if len(s) % 2:
            raise ValueError("Malformed station readings")
        key = [z["station"]["id"], z["data-type"]["id"]]
        values = [[day, value] for day, value in zip(s[::2], s[1::2])
                  if "1975" <= day[:4] <= "2024"]
        return json.dumps([key, values], separators=(",", ":"), allow_nan=False).encode()
    if name == "gfz.txt":
        rows = [r for r in raw.splitlines() if b"1960" <= r[:4] <= b"2024" and r[:4].isdigit()]
    elif name == "ice.csv":
        rows = [b"Year,Month,Day,Extent,Missing"] + [
            b",".join(r.split(b",", 5)[:5])
            for r in raw.splitlines() if b"1990" <= r[:4] <= b"2024" and r[:4].isdigit()]
    elif name == "ber.csv":
        lines = raw.splitlines()
        rows = [lines[0]] + [r for r in lines if r.startswith(b"BER;")
                             and b"1960" <= r[10:14] <= b"2024"]
    else:
        return raw
    return b"\n".join(rows) + b"\n"


def _source(name):
    url, digest = SOURCES[name]
    path = CACHE / name
    cached = path.is_file()
    if cached:
        raw = path.read_bytes()
    else:
        try:
            with urlopen(url, timeout=120) as response:
                raw = response.read()
        except URLError as exc:
            if not isinstance(exc.reason, SSLCertVerificationError):
                raise
            # Some installations of Python lack the intermediate CA for GFZ.
            # Use the system certificate store, still requiring valid TLS.
            raw = subprocess.check_output(["curl", "-fsSL", "--max-time", "120", url])
    content = _window(name, raw)
    expected = WINDOWS.get(name, digest)
    if sha256(content).hexdigest() != expected:
        raise ValueError(f"Changed SHA-256 for {name}. Restore original file {digest}")
    if not cached:
        CACHE.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as out:
            out.write(raw)
        Path(out.name).replace(path)
    return BytesIO(content)


def _partition(keys):
    """Treat blocks as indivisible, keeping close to 20 percent by row count."""
    blocks = np.asarray(keys)
    rng = np.random.default_rng(SEED)

    def holdout(current):
        _, ix, counts = np.unique(current, axis=0, return_inverse=True, return_counts=True)
        order = rng.permutation(len(counts))
        cutoff = 1 + np.argmin(np.abs(5 * counts[order].cumsum()[:-1] - len(current)))
        return np.isin(ix.reshape(-1), order[:cutoff])

    test = holdout(blocks)
    folds = 2 * test.astype(np.int64)
    folds[~test] = holdout(blocks[~test])
    return folds


def _rrmode():
    index = pd.read_fwf(_source("stars.txt"), header=None,
                        colspecs=[(0, 20), (38, 42), (44, 55), (56, 67)],
                        names=["id", "mode", "ra", "dec"])
    magnitudes = pd.concat([pd.read_csv(_source(name), sep=r"\s+", header=None, usecols=range(3),
                                        na_values="-", names=["id", "I", "V"])
                            for name in ("rrab.txt", "rrc.txt")])
    z = index[index["mode"].isin(["RRab", "RRc"])].merge(magnitudes, on="id", validate="1:1")
    z = z.dropna().drop_duplicates(["ra", "dec"], keep=False).sort_values("id")

    def degrees(s):
        parts = s.str.split(":", expand=True).astype(float).to_numpy()
        return np.sign(parts[:, 0]) * (np.abs(parts) @ np.array([1., 1/60, 1/3600]))

    x = np.column_stack((15*degrees(z.ra), degrees(z.dec), z.I, z.V))
    return x, z["mode"] == "RRab", _partition(np.floor(2*x[:, :2])), None


def _reef():
    cols = ["Latitude_Degrees", "Longitude_Degrees", "Date_Year", "Date_Month",
            "Date_Day", "Depth_m", "Temperature_Kelvin"]
    z = pd.read_csv(_source("coral.csv"), na_values="nd", low_memory=False,
                    usecols=cols+["Percent_Bleaching", "Sample_ID"])
    z = z.dropna().sort_values("Sample_ID", kind="stable")
    # Keep one observed sample for each reported coordinate, date and depth.
    z = z.drop_duplicates(cols[:6])
    x = z[cols].to_numpy()
    return x, z.Percent_Bleaching > 0, _partition(np.floor(x[:, :2])), None


def _front():
    with ZipFile(_source("wgms.zip")) as archive:
        z = pd.read_csv(archive.open("data/front_variation.csv"), low_memory=False)
        sites = pd.read_csv(archive.open("data/glacier.csv"), low_memory=False)
    z = z[(z.series_id == 0) & z.end_method.eq("direct") & z.length_change.notna()]
    sites = sites[sites.parent_glacier_id.isna()][["id", "latitude", "longitude"]]
    z = z.merge(sites, left_on="glacier_id", right_on="id", validate="m:1")
    z = z.dropna(subset=["latitude", "longitude"]).sort_values(["glacier_id", "end_date"])
    z = z.drop_duplicates(["latitude", "longitude", "begin_date", "end_date"], keep=False)
    start, end = (pd.to_datetime(z[c], errors="coerce") for c in ("begin_date", "end_date"))
    days = (end - start).dt.days
    valid = days.between(270, 460)
    x = np.column_stack((z.latitude, z.longitude, start.dt.year, start.dt.day_of_year, days))[valid]
    return x, z.length_change[valid] < 0, _partition(np.floor(x[:, :2]*10)), [0, 1, 2, 2, 3]


def _ozone():
    a = pd.read_csv(_source("aero.zip"), compression="zip", encoding="latin1", low_memory=False)
    a = a[(a["State Code"] == 6) & (a.POC == 1) & (a["Observation Percent"] >= 75)
          & (a["Pollutant Standard"] == "Ozone 8-hour 2015") & (a["Event Type"] != "Excluded")]
    a = a.copy()
    a["date"] = pd.to_datetime(a["Date Local"])
    site = ["County Code", "Site Num"]
    coords = ["Latitude", "Longitude"]
    moving = a.groupby(site)[coords].transform("nunique").max(axis=1) > 1
    a = a[~moving]
    # The eight-hour average may extend past midnight. Leave a full date between starts.
    key = site + ["date"]
    target = a[key+["1st Max Value"]].rename(columns={"1st Max Value": "future"})
    target["date"] -= pd.Timedelta(days=2)
    a = a.merge(target, on=key, validate="1:1").sort_values(key)
    a["day"] = a.date.dt.day_of_year
    cols = coords + ["day", "Arithmetic Mean", "1st Max Value", "1st Max Hour"]
    a = a.dropna(subset=cols+["future"]).drop_duplicates(coords+["date"], keep=False)
    if len(a) > 35000:
        take = np.random.default_rng(SEED).choice(len(a), 30000, replace=False)
        a = a.iloc[np.sort(take)]
    x = a[cols].to_numpy()
    return x, a.future > .070, _partition(np.floor(x[:, :2])), None


def _calendar(df, start, validation, test, history, horizon, labels, fields, groups):
    """Use a daily grid. Keep the whole feature/label window in one calendar year."""
    dates = pd.date_range(f"{start}-01-01", "2024-12-31", freq="D")
    a = df.reindex(dates)
    a["year"], a["month"], a["day"] = dates.year, dates.month, dates.day
    a["target"] = labels.reindex(dates)
    valid = ((dates - pd.Timedelta(days=history)).year == dates.year)
    valid &= ((dates + pd.Timedelta(days=horizon)).year == dates.year)
    z = a.loc[valid, fields+["target"]].dropna()
    folds = np.searchsorted([validation, test], z.year, side="right")
    return z[fields], z.target, folds, groups


def _at(values, offset):
    """Index the observation made on t + offset by the prediction date t."""
    return values.shift(-offset, freq="D")


def _less(a, b):
    a, b = a.align(b, join="inner")
    return (a < b).where(a.notna() & b.notna())


def _arctic():
    z = pd.read_csv(_source("ice.csv"), skipinitialspace=True)
    z.index = pd.to_datetime(z[["Year", "Month", "Day"]])
    e = z.Extent.where((z.Missing == 0) & (z.Extent > 0))
    data = pd.DataFrame({"e": e, "week": _at(e, -7), "yesterday": _at(e, -1)})
    y = _less(_at(e, 8), _at(e, 1))
    return _calendar(data, 1990, 2012, 2018, 7, 8, y,
                     ["year", "month", "day", "e", "yesterday", "week"], [0, 1, 2, 3, 3, 3])


def _bernsummer():
    cols = ["tre200d0", "tre200dx", "tre200dn", "ure200d0", "prestad0", "rre150d0"]
    z = pd.read_csv(_source("ber.csv"), sep=";", usecols=cols+["reference_timestamp"])
    z.index = pd.to_datetime(z.reference_timestamp, format="%d.%m.%Y %H:%M")
    high = _at(z.tre200dx, 2)
    return _calendar(z, 1960, 2002, 2012, 0, 2, (high >= 25).where(high.notna()),
                     ["year", "month", "day"] + cols, [0, 0, 0, 1, 2, 3, 4, 5, 6])


def _kpstorm():
    z = pd.read_csv(_source("gfz.txt"), sep=r"\s+", header=None)
    z.index = pd.to_datetime(dict(year=z[0], month=z[1], day=z[2]))
    z = z[z[27] >= 1]  # definitive Kp
    indices = list(range(7, 15))
    z[indices + [25]] = z[indices + [25]].replace([-1.0], np.nan)
    high = _at(z[indices].max(axis=1, skipna=False), 1)
    return _calendar(z, 1960, 2002, 2012, 0, 1, (high >= 5).where(high.notna()),
                     ["year", "month", "day", 6, 25] + indices, [0, 1, 2, 3, 4] + [5]*8)


def _river():
    def series(name):
        _, observations = json.load(_source(name))
        dates, values = zip(*observations)
        s = pd.Series(values, index=pd.to_datetime(dates), dtype=float)
        return s.where(s >= 0)
    flow = series("thames.json2")
    data = pd.DataFrame({"flow": flow, "prior": _at(flow, -1),
                         "upstream": series("thames2.json2"), "rain": series("rain.json2")})
    y = _less(_at(flow, 2), _at(flow, 3))
    return _calendar(data, 1975, 2009, 2016, 1, 3, y,
                     ["year", "month", "day", "flow", "prior", "upstream", "rain"],
                     [0, 0, 0, 1, 1, 2, 3])


def _prepare(features, labels, folds, groups):
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    folds = np.asarray(folds)
    groups = np.asarray(groups if groups is not None else np.arange(x.shape[1]), dtype=np.int64)
    if (not 1500 <= len(x) <= 35000 or len(x) != len(y) or len(x) != len(folds)
            or not np.isfinite(x).all() or x.shape[1] > 80 or len(groups) != x.shape[1]
            or not 4 <= len(np.unique(groups)) <= 32
            or not np.array_equal(np.unique(groups), np.arange(groups.max()+1))
            or not np.array_equal(np.unique(folds), [0, 1, 2])
            or any(not np.array_equal(np.unique(y[folds == k]), [0, 1]) for k in range(3))):
        raise ValueError("Invalid 182 task")
    profile = pd.util.hash_pandas_object(pd.DataFrame(x + 0.), index=False).to_numpy()
    if sum(len(np.unique(profile[folds == k])) for k in range(3)) != len(np.unique(profile)):
        raise ValueError("Encoded profiles cross folds")
    train = folds != 2
    tr, val = (np.flatnonzero(folds[train] == k).astype(np.int64) for k in (0, 1))
    return x[train], y[train], x[~train], y[~train], tr, val, groups


_BUILDERS = {
    "rrmode": _rrmode, "reef": _reef, "front": _front, "ca8h": _ozone,
    "arctic": _arctic, "bernsummer": _bernsummer, "kpstorm": _kpstorm, "river": _river,
}
TASKS = tuple(_BUILDERS)


def load(name):
    """Return x, y, test, yt, tr, val, groups with zero-based indices."""
    if name not in TASKS:
        raise ValueError(f"Unknown task {name!r}")
    return _prepare(*_BUILDERS[name]())
