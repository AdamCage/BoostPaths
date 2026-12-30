"""Eight observational tasks, study 194. No model fitting."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd


CACHE = Path("outputs/wide194/science/v1")
SEED = 194011
SOURCES = {
    "sdss.csv": (
        "https://skyserver.sdss.org/dr18/SkyServerWS/SearchTools/SqlSearch?cmd=SELECT%20s.specObjID%2C%20s.bestObjID%2C%20s.plate%2C%20s.class%2C%20p.ra%2C%20p.dec%2C%20p.psfMag_u%2C%20p.psfMag_g%2C%20p.psfMag_r%2C%20p.psfMag_i%2C%20p.psfMag_z%2C%20p.modelMag_u%2C%20p.modelMag_g%2C%20p.modelMag_r%2C%20p.modelMag_i%2C%20p.modelMag_z%2C%20p.petroR50_r%2C%20p.petroR90_r%2C%20p.expAB_r%2C%20p.deVAB_r%2C%20p.fracDeV_r%2C%20p.extinction_r%20FROM%20SpecObj%20AS%20s%20JOIN%20PhotoObj%20AS%20p%20ON%20s.bestObjID%3Dp.objID%20WHERE%20s.plate%20BETWEEN%20266%20AND%20340%20AND%20s.zWarning%3D0%20AND%20p.clean%3D1%20AND%20s.class%20IN%20(%27GALAXY%27%2C%27QSO%27)%20ORDER%20BY%20s.specObjID&format=csv",
        "63db9fa05198dca137e0512e8cdc334494b545f38bcd613e80e87ee51cbb4e23"),
    "boat.zip": (
        "https://storage.googleapis.com/calcofi-db/publish/zip/calcofi_bottle/3e465d33581998ad26b9d20c/calcofi_bottle_v2026.12.22_csv.zip",
        "6ff5913cbaf7a99032c6d8b04b4c80f2439fe5d7633d96988fa891b1c84c1627"),
    "sites.csv": (
        "https://www.epa.gov/system/files/other-files/2026-06/nrsa2324_siteinfo.csv",
        "f7d14cf1574d12828b3aa97bd7b08b95f22aec2115753d5b75514f8eed43d013"),
    "rivers.csv": (
        "https://www.epa.gov/system/files/other-files/2026-06/nrsa2324_waterchemistry.csv",
        "b34d3f9c4b4bdc763cb5e53a856bbab329f1646d248f223f78e9404bc4560d71"),
    "dwd.zip": (
        "https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/daily/kl/historical/tageswerte_KL_00433_19480101_20251231_hist.zip",
        "33b26c7013fd3f592291f7544197c25b3cea88d1cfd33d07d015e2fbb0271785"),
    "knmi.zip": (
        "https://cdn.knmi.nl/knmi/map/page/klimatologie/gegevens/daggegevens/etmgeg_260.zip",
        "7446c5a0027e227aeedd7c0463a87a97d4163573e699c1626af83e617404d143"),
    "air.zip": (
        "https://archive.ics.uci.edu/static/public/360/air+quality.zip",
        "d4a64013fb385288a8a48d9d193ca7079b2e1bbddf6f8d458feb8c08ab2b8a2a"),
    "jena.zip": (
        "https://www.bgc-jena.mpg.de/wetter/data/mpi_roof_2024.zip",
        "3ce424b9d1671ebc26c09921c7d4f9444282acb1e8a5f020d90a156287ba83aa"),
    "jena3.zip": (
        "https://www.bgc-jena.mpg.de/wetter/data/mpi_roof_2025.zip",
        "03c2d7bf9db265628edb60110f8a7368cf1c0be99bfc90fa32bb166ba6aa489c"),
    "us2017.txt": (
        "https://www.ncei.noaa.gov/pub/data/uscrn/products/daily01/2017/CRND0103-2017-OH_Wooster_3_SSE.txt",
        "dcff5cbd67278f82d85961f6cefc9330486db0e5a69c8b4a75ae8c514aa15bf0"),
    "us2018.txt": (
        "https://www.ncei.noaa.gov/pub/data/uscrn/products/daily01/2018/CRND0103-2018-OH_Wooster_3_SSE.txt",
        "f027b7eb6409c54e5748ef5e924b08b2338842b40d76af2c4fa629ba46d0145d"),
    "us2019.txt": (
        "https://www.ncei.noaa.gov/pub/data/uscrn/products/daily01/2019/CRND0103-2019-OH_Wooster_3_SSE.txt",
        "c100758037ce526290aa7a8ed087e4c3c1bc1a53a34546b77b0f7cd4755bef1c"),
    "us2020.txt": (
        "https://www.ncei.noaa.gov/pub/data/uscrn/products/daily01/2020/CRND0103-2020-OH_Wooster_3_SSE.txt",
        "ac49a300070511c0dd419ac8338ecb74e5d9c59c3346ea5e827e65aca0eab291"),
    "us2021.txt": (
        "https://www.ncei.noaa.gov/pub/data/uscrn/products/daily01/2021/CRND0103-2021-OH_Wooster_3_SSE.txt",
        "eb906a62c3ad55212407182592411c7f6c6b8238a235d5c031c342647a9e127d"),
    "us2022.txt": (
        "https://www.ncei.noaa.gov/pub/data/uscrn/products/daily01/2022/CRND0103-2022-OH_Wooster_3_SSE.txt",
        "dcb2661601e5b8aa5f805839a90574b0b01f8bdc86fe1f66afb8b571e50b07ae"),
    "us2023.txt": (
        "https://www.ncei.noaa.gov/pub/data/uscrn/products/daily01/2023/CRND0103-2023-OH_Wooster_3_SSE.txt",
        "255a1bd7bda2d7c877664a2e213f3d817bb722b506661a9c308fa0bbe23bebd5"),
    "us2024.txt": (
        "https://www.ncei.noaa.gov/pub/data/uscrn/products/daily01/2024/CRND0103-2024-OH_Wooster_3_SSE.txt",
        "4616c7384b8ce458bb5a5e52d5f4bbb91ce795d2eb6479f4f7e052879424f9f5"),
    "us2025.txt": (
        "https://www.ncei.noaa.gov/pub/data/uscrn/products/daily01/2025/CRND0103-2025-OH_Wooster_3_SSE.txt",
        "157f7a603db3f7785ba37f894786627fef6e6150561405c17be805c5e129d3de"),
}


def _knmi_window(raw):
    """The KNMI file grows daily. Pin the complete closed window, including schema."""
    with ZipFile(BytesIO(raw)) as archive:
        rows = archive.read("etmgeg_260.txt").splitlines()
    return b"\n".join(r for r in rows if r.startswith(b"# STN,")
                      or (r.startswith(b"  260,") and b"1970" <= r[6:10] <= b"2024"))


def _valid(name, data):
    if name == "knmi.zip":
        return sha256(_knmi_window(data)).hexdigest() == "722432eac662542b5c44782cf920ae992b939a0c0a0776e3d99275518faf3260"
    return sha256(data).hexdigest() == SOURCES[name][1]


def _source(name):
    url, digest = SOURCES[name]
    path = CACHE / name
    if not path.is_file():
        CACHE.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=120) as response:
            data = response.read()
        if not _valid(name, data):
            raise ValueError(f"Changed upstream {name}. Restore v1 SHA-256 {digest}")
        with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as out:
            out.write(data)
        Path(out.name).replace(path)
    if not _valid(name, path.read_bytes()):
        raise ValueError(f"Invalid v1 SHA-256 for {name}")
    return path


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


def _spectra():
    a = pd.read_csv(_source("sdss.csv"), skiprows=1)
    cols = [k+n for k in ("psfMag_", "modelMag_") for n in "ugriz"]
    cols.extend(["petroR50_r", "petroR90_r", "expAB_r", "deVAB_r", "fracDeV_r", "extinction_r"])
    z = a.dropna().drop_duplicates("bestObjID", keep=False)
    z = z[z["class"].isin(["GALAXY", "QSO"]) & (z[cols] > -999).all(axis=1)]
    z = z[(z.petroR50_r > 0) & (z.petroR90_r > 0)].drop_duplicates(cols, keep=False)
    return z[cols], z["class"] == "QSO", _partition(z.plate)


def _water():
    cols = [k+"_RESULT" for k in ("CALCIUM", "CHLORIDE", "COLOR", "COND", "DOC",
            "MAGNESIUM", "NTL", "POTASSIUM", "PTL", "SILICA", "SODIUM", "SULFATE")]
    obs = pd.read_csv(_source("rivers.csv"), encoding="latin1", low_memory=False)
    sites = pd.read_csv(_source("sites.csv"), encoding="latin1", low_memory=False)
    keys = ["UID", "SITE_ID", "UNIQUE_ID"]
    z = obs[obs.VISIT_NO == 1].merge(sites[keys+["HUC8", "STRAH_CAT"]], on=keys, validate="m:1")
    z = z.sort_values("UID").drop_duplicates("UNIQUE_ID").drop_duplicates("SITE_ID")
    z = z[z.STRAH_CAT.isin(["RV", "LS", "SS"])].dropna(subset=cols+["HUC8"])
    z = z.drop_duplicates(cols, keep=False)
    return z[cols], z.STRAH_CAT == "RV", _partition(z.HUC8.to_numpy(dtype=str))


def _time(z, label, horizon, val, test):
    """Horizon in hours. Exclude boundary-straddling examples."""
    z = z.sort_index()
    if not z.index.is_unique:
        raise ValueError("Duplicated timestamps")
    cuts = pd.to_datetime([val, test])
    folds = cuts.searchsorted(z.index, side="right")
    target = label.reindex(z.index)
    mask = ((folds == cuts.searchsorted(z.index+pd.Timedelta(hours=horizon), side="right"))
            & target.notna() & z.notna().all(axis=1) & ~z.duplicated(keep=False))
    return z.loc[mask], target.loc[mask], folds[mask]


def _at(a, hours):
    return a.shift(-hours, freq="h").reindex(a.index)


def _snow():
    with ZipFile(_source("dwd.zip")) as archive:
        file = next(n for n in archive.namelist() if n.startswith("produkt_klima_tag_"))
        z = pd.read_csv(archive.open(file), sep=";", skipinitialspace=True, na_values=-999)
    z.index = pd.to_datetime(z.MESS_DATUM.astype(str), format="%Y%m%d")
    z = z.loc["1975":"2008"]
    fields = "FX FM RSK SDK NM VPM PM TMK UPM TXK TNK TGK".split()
    depth = _at(z.SHK_TAG, 48)
    return _time(z[fields], (depth > 0).where(depth.notna()), 48, "1997-01-01", "2002-01-01")


def _fog():
    raw = _knmi_window(_source("knmi.zip").read_bytes())
    a = pd.read_csv(BytesIO(raw), encoding="latin1", skipinitialspace=True)
    a.index = pd.to_datetime(a.YYYYMMDD.astype(str), format="%Y%m%d")
    a = a.loc["1970":"2024"]
    fields = "DDVEC FG FHX FHN FXX TG TN TX Q DR RH PG NG UG".split()
    vis = _at(a.VVN, 24)
    return _time(a[fields], (vis < 10).where(vis.notna()), 24, "2005-01-01", "2014-01-01")


def _air():
    with ZipFile(_source("air.zip")) as archive:
        a = pd.read_csv(archive.open("AirQualityUCI.csv"), sep=";", decimal=",", na_values=-200)
    a = a.dropna(subset=["Date", "Time"])
    a.index = pd.to_datetime(a.Date+" "+a.Time, format="%d/%m/%Y %H.%M.%S")
    a = a[~a.index.duplicated(keep=False)]
    fields = ["CO(GT)", "PT08.S1(CO)", "PT08.S2(NMHC)", "NOx(GT)", "PT08.S3(NOx)",
              "PT08.S4(NO2)", "PT08.S5(O3)", "T", "RH"]
    no2 = _at(a["NO2(GT)"], 1)
    return _time(a[fields], (no2 > 200).where(no2.notna()), 1, "2004-12-01", "2005-02-01")


def _jena():
    a = pd.concat([pd.read_csv(_source(n), encoding="latin1", na_values=-9999)
                   for n in ("jena.zip", "jena3.zip")])
    a.index = pd.to_datetime(a["Date Time"], format="%d.%m.%Y %H:%M:%S")
    a = a[~a.index.duplicated(keep=False)].sort_index()
    # Six distinct 10-minute observations strictly after each hour mark.
    rain = a["rain (mm)"]
    amounts = pd.concat([rain.shift(-m, freq="min") for m in range(10, 61, 10)], axis=1, sort=True)
    total = amounts.sum(axis=1, min_count=6)
    cols = ["p (mbar)", "T (degC)", "rh (%)", "wv (m/s)", "max. wv (m/s)", "wd (deg)",
            "rain (mm)", "raining (s)", "SWDR (W/m²)", "PAR (µmol/m²/s)", "CO2 (ppm)"]
    return _time(a.loc[a.index.minute == 0, cols], (total > 0).where(total.notna()), 1,
                 "2025-04-15", "2025-08-08")


def _soil():
    a = pd.concat([pd.read_csv(_source(f"us{year}.txt"), sep=r"\s+", header=None,
                              na_values=[-99, -9999]) for year in range(2017, 2026)])
    a.index = pd.to_datetime(a[1].astype(str), format="%Y%m%d")
    fields = [5, 6, 8, 9, 10, 12, 13, 14, 15, 16, 17, 18, 19, 23, 24]
    future, prior = _at(a[18], 48), _at(a[18], 24)
    return _time(a[fields], (future > prior).where(future.notna() & prior.notna()), 48,
                 "2022-10-01", "2024-03-15")


def _make_casts(raw):
    """The source distributes a 1.29 GB long table. Read it once in chunks."""
    with ZipFile(raw) as z:
        obs = next(k for k in z.namelist() if k.endswith("/obs.csv"))
        columns = ["sample_key", "latitude", "longitude", "depth_min_m", "datetime",
                   "site_key", "measurement_type", "measurement_value", "measurement_qual"]
        fields = ["temperature", "salinity", "nitrate", "nitrite", "silicate", "phosphate", "oxygen_ml_l"]
        frames = []
        with z.open(obs) as archive:
            for a in pd.read_csv(archive, usecols=columns, chunksize=180000, low_memory=False):
                a = a[(a.datetime >= "2010") & a.measurement_type.isin(fields) & a.measurement_qual.isna()]
                if len(a):
                    frames.append(a)
    a = pd.concat(frames)
    meta = ["latitude", "longitude", "depth_min_m", "datetime", "site_key"]
    table = a.pivot(index="sample_key", columns="measurement_type", values="measurement_value")
    z = a.drop_duplicates("sample_key").set_index("sample_key")[meta].join(table[fields]).dropna()
    z = z.drop_duplicates(["latitude", "longitude", "datetime", "depth_min_m"], keep=False)
    return z.sort_index().to_csv(index=False, lineterminator="\n", float_format="%.12g").encode()


def _bottles():
    src = _source("boat.zip")
    # Verify even the derived CSV before use. Store atomically for concurrent reads.
    cache = CACHE/"casts.csv"
    present = cache.exists()
    data = cache.read_bytes() if present else _make_casts(src)
    if sha256(data).hexdigest() != "6ea370f2d9394b2ec771b5ad35549e06f3021ba3c32609fe918d73ca7f506576":
        raise ValueError("Invalid CalCOFI SHA-256")
    if not present:
        with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as out:
            out.write(data)
        Path(out.name).replace(cache)
    a = pd.read_csv(BytesIO(data))
    a["date"] = (pd.to_datetime(a.datetime)-pd.Timestamp("2010-01-01")).dt.days
    cols = ["latitude", "longitude", "date", "depth_min_m", "temperature", "salinity",
            "nitrate", "nitrite", "silicate", "phosphate"]
    a = a.drop_duplicates(cols, keep=False)
    return a[cols], a.oxygen_ml_l < 1.4, _partition(a.site_key.to_numpy(dtype=str))


def _prepare(features, labels, folds):
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    folds = np.asarray(folds)
    groups = np.asarray(np.arange(x.shape[1]), dtype=np.int64)
    if (not 1800 <= len(x) <= 40000 or len(x) != len(y) or len(x) != len(folds)
            or not np.isfinite(x).all() or x.shape[1] > 96 or len(groups) != x.shape[1]
            or not 8 <= len(np.unique(groups)) <= 32
            or not np.array_equal(np.unique(groups), np.arange(groups.max()+1))
            or not np.array_equal(np.unique(folds), [0, 1, 2])
            or any(not np.array_equal(np.unique(y[folds == k]), [0, 1]) for k in range(3))):
        raise ValueError("Invalid 194 task")
    profile = pd.util.hash_pandas_object(pd.DataFrame(x + 0.), index=False).to_numpy()
    if sum(len(np.unique(profile[folds == k])) for k in range(3)) != len(np.unique(profile)):
        raise ValueError("Encoded profiles cross folds")
    train = folds != 2
    tr, val = (np.flatnonzero(folds[train] == k).astype(np.int64) for k in (0, 1))
    return x[train], y[train], x[~train], y[~train], tr, val, groups


_BUILDERS = {"spectra": _spectra, "riversize": _water, "bottles": _bottles, "snowpack": _snow,
             "lowvis": _fog, "airno2": _air, "rainhour": _jena, "soilrise": _soil}
TASKS = tuple(_BUILDERS)


def load(name):
    """Return x, y, test, yt, tr, val, groups with zero-based indices."""
    if name not in TASKS:
        raise ValueError(f"Unknown task {name!r}")
    return _prepare(*_BUILDERS[name]())
