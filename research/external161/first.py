"""External panel 161, group A. Numeric arrays only, with train-only preprocessing."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import tempfile
import time
import urllib.parse as up
import urllib.request as ur
import zipfile

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


TASKS = ("cfs2017", "chifood", "beijing", "fpafod")
P = Path(__file__).resolve().parents[2] / "outputs/external161/first"
CFS = "https://www2.census.gov/programs-surveys/cfs/datasets/2017/CFS%202017%20PUF%20CSV.zip"
BEIJING = "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip"
CHI = "https://data.cityofchicago.org/resource/4ijn-s7e5.csv?" + up.urlencode({
    "$select": "inspection_id,license_,facility_type,risk,address,inspection_date,inspection_type,results,latitude,longitude",
    "$where": "inspection_date >= '2019-01-01' and inspection_date < '2025-01-01' and license_ > 0 and results in ('Pass','Fail','Pass w/ Conditions')",
    "$order": "inspection_id", "$limit": 100000})
SHA = {
    "cfs.zip": "b27d703975b920077b2375b8de6403f564d9866d4f0a7efa7e95347664cd0884",
    "cfs300.csv": "9092c4655133ab77ca20e7a49289115b0964c3eb3a0bcec10264038f49c812d6",
    "chicago.csv": "8f3c30530f03e2abab8c431a0cb0b5a2ca92ce05a93156952cb8e1b78e9c631c",
    "beijing.zip": "b04da438b2f331ac0ffd45aebdfec0d20d2367feb5f6948c4b1f7ce1191e33c4",
    "fpa": "6989037175e6c395bb2d5f729cc423cf2c36149af123a5917b610d7c6fb1bdd5",
}


def _save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(data)
    Path(stream.name).replace(path)


def _cached(name, url=None, make=None):
    path = P / name
    if path.exists():
        with path.open('rb') as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    else:
        if make is not None:
            data = make()
        else:
            with ur.urlopen(ur.Request(url, headers={"User-Agent": "BoostPaths public benchmark 161"}),
                            timeout=150) as stream:
                data = stream.read()
        checksum = hashlib.sha256(data).hexdigest()
        if checksum == SHA[name]:
            _save(path, data)
    if checksum != SHA[name]:
        raise ValueError(f"{name} SHA256 mismatch: {checksum}")
    return path


def cfs_sample(path):
    selected = np.zeros(5_978_523, dtype=bool)
    selected[np.random.default_rng(161011).choice(len(selected), 300000, replace=False)] = True
    with zipfile.ZipFile(path) as archive, archive.open('CFS 2017 PUF CSV.csv') as table:
        out = io.BytesIO()
        out.write(next(table))
        for keep, line in zip(selected, table, strict=True):
            if keep:
                out.write(line)
    return out.getvalue()


def _components(*keys):
    """Transitive links. Missing object identifiers do not connect unrelated rows."""
    n = len(keys[0])
    nodes = np.arange(n)
    left, right = [], []
    count = n
    for key in keys:
        if len(key) != n:
            raise ValueError("Inconsistent object keys")
        ids, levels = pd.factorize(key, sort=False)
        valid = ids >= 0
        left.append(nodes[valid])
        right.append(ids[valid]+count)
        count += len(levels)
    a, b = np.concatenate(left), np.concatenate(right)
    graph = coo_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(count, count))
    return connected_components(graph, directed=False)[1][:n]


def _partitions(keys):
    ids, _ = pd.factorize(keys, sort=True)
    if np.any(ids < 0):
        raise ValueError("Missing partition key")
    sizes = np.bincount(ids)
    if len(sizes) < 3:
        raise ValueError("Need three independent groups")
    order = np.random.default_rng(161013).permutation(len(sizes))
    prefix = sizes[order].cumsum()
    a, b = [1+np.argmin(np.abs(prefix - len(keys)*q)) for q in (.64, .80)]
    if not a < b < len(sizes):
        raise ValueError("Infeasible group sizes")
    part = np.zeros(len(sizes), dtype=np.int64)
    part[order[a:b]] = 1
    part[order[b:]] = 2
    return part[ids]


def _cfs():
    archive = _cached("cfs.zip", CFS)
    path = _cached("cfs300.csv", make=lambda: cfs_sample(archive))
    cols = ("SHIPMT_ID", "ORIG_CFS_AREA", "NAICS", "SCTG", "QUARTER",
            "SHIPMT_VALUE", "SHIPMT_WGHT", "SHIPMT_DIST_GC", "TEMP_CNTL_YN")
    d = pd.read_csv(path, usecols=list(cols), dtype=str)
    if (len(d) != 300000 or d.SHIPMT_ID.duplicated().any()
            or not d.TEMP_CNTL_YN.isin(["Y", "N"]).all()):
        raise ValueError("Unknown or duplicated shipment")
    frame = d[["SHIPMT_VALUE", "SHIPMT_WGHT", "SHIPMT_DIST_GC", "QUARTER", "NAICS", "SCTG"]].copy()
    frame["NAICS"] = frame.NAICS.str[:2]
    return (frame, d.TEMP_CNTL_YN.eq("Y"), _partitions(d.ORIG_CFS_AREA),
            dict(QUARTER=4, NAICS=9, SCTG=16))


def _chicago():
    d = pd.read_csv(_cached("chicago.csv", CHI), low_memory=False)
    if (len(d) != 87331 or d.inspection_id.duplicated().any() or d.license_.le(0).any()
            or not d.results.isin(["Pass", "Fail", "Pass w/ Conditions"]).all()):
        raise ValueError("Unknown or duplicated inspection")
    d = d.sort_values("inspection_id").drop_duplicates(["license_", "inspection_date"]).copy()
    stamp = pd.to_datetime(d.inspection_date)
    d["year"], d["month"], d["day"], d["weekday"] = (
        stamp.dt.year, stamp.dt.month, stamp.dt.day, stamp.dt.dayofweek)
    address = d.address.str.casefold().str.replace("[^a-z0-9]", "", regex=True).replace("", np.nan)
    point = d.latitude.round(5).astype("string") + "," + d.longitude.round(5).astype("string")
    objects = _components(d.license_, address, point)
    frame = d[["year", "month", "day", "weekday", "latitude", "longitude",
               "facility_type", "risk", "inspection_type"]].copy()
    return (frame, d.results.eq("Fail"), _partitions(objects),
            dict(facility_type=12, risk=3, inspection_type=10))


def _beijing():
    with zipfile.ZipFile(_cached("beijing.zip", BEIJING)) as archive:
        raw = archive.read("PRSA2017_Data_20130301-20170228.zip")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        frames = [pd.read_csv(z.open(name)) for name in sorted(z.namelist()) if name.endswith(".csv")]
    d = pd.concat(frames, ignore_index=True)
    d["date"] = pd.to_datetime(d[["year", "month", "day", "hour"]])
    if len(d) != 420768 or d.duplicated(["station", "date"]).any():
        raise ValueError("Invalid Beijing panel")
    d = d.sort_values(["station", "date"]).reset_index(drop=True)
    nxt = d.groupby("station")[["date", "RAIN"]].shift(-1)
    eligible = nxt.RAIN.ge(0) & nxt.date.eq(d.date + pd.Timedelta(hours=1))
    part = np.full(len(d), -1, dtype=np.int64)
    boundaries = pd.to_datetime(["2014-05-01", "2016-03-01", "2016-08-01", "2017-03-01"])
    for k in range(3):
        stop = boundaries[k+1] - pd.Timedelta(days=int(k < 2))
        part[d.date.ge(boundaries[k]) & nxt.date.lt(stop) & eligible] = k
    frame = d.loc[part >= 0, ["year", "month", "day", "hour", "TEMP", "PRES", "DEWP", "WSPM",
                              "PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "wd"]]
    return frame, nxt.RAIN.loc[part >= 0].gt(0), part[part >= 0], dict(wd=16)


FPA_URL = "https://apps.fs.usda.gov/arcx/rest/services/EDW/EDW_FireOccurrenceCurrentEdition_01/MapServer/0/query?"
FPA_WHERE = "fire_year BETWEEN 2018 AND 2021 AND nwcg_cause_classification IN ('Natural','Human')"
FPA_FIELDS = ("objectid,fod_id,ics_209_plus_incident_join_id,ics_209_plus_complex_join_id,"
              "fire_year,discovery_doy,discovery_time,latitude,longitude,nwcg_cause_classification")
FPA_ROWS = 259264


def fpa_page(offset):
    P.mkdir(parents=True, exist_ok=True)
    query = up.urlencode(dict(where=FPA_WHERE, outFields=FPA_FIELDS, orderByFields='objectid',
                              resultOffset=offset, resultRecordCount=2000, returnGeometry='false', f='json'))
    p = P / f'fpa_{offset:06d}.json'
    if p.exists():
        return p.read_bytes()
    for attempt in range(4):
        try:
            with ur.urlopen(ur.Request(FPA_URL + query, headers={"User-Agent":"BoostPaths public benchmark 161"}), timeout=70) as stream:
                raw = stream.read()
            if len(json.loads(raw)['features']) != min(2000, FPA_ROWS-offset):
                raise ValueError(f'Unexpected FPA page size at {offset}')
            _save(p, raw)
            return raw
        except (OSError, KeyError, ValueError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def _fires():
    fields = FPA_FIELDS.split(",")
    cols = {k: [] for k in fields}
    h = hashlib.sha256()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for raw in pool.map(fpa_page, range(0, FPA_ROWS, 2000)):
            h.update(raw)
            for record in json.loads(raw)["features"]:
                for k, col in cols.items():
                    col.append(record["attributes"][k])
    if h.hexdigest() != SHA["fpa"]:
        raise ValueError(f"FPA SHA256 mismatch: {h.hexdigest()}")
    d = pd.DataFrame(cols)
    if (len(d) != FPA_ROWS or d.fod_id.duplicated().any() or d.objectid.duplicated().any()
            or not d.objectid.is_monotonic_increasing or not d.fire_year.between(2018, 2021).all()
            or not d.nwcg_cause_classification.isin(["Natural", "Human"]).all()):
        raise ValueError("Invalid FPA identifiers or category")
    frame = d[["fire_year", "discovery_doy", "latitude", "longitude"]]
    if (not frame.discovery_doy.between(1, 366).all() or not frame.latitude.between(-90, 90).all()
            or not frame.longitude.between(-180, 180).all()):
        raise ValueError("Invalid event date or coordinates")
    blocks = pd.MultiIndex.from_arrays([np.floor(frame.latitude), np.floor(frame.longitude)])
    # An incident can also be another record's complex. Give both keys one namespace.
    keys = pd.concat([d.ics_209_plus_incident_join_id, d.ics_209_plus_complex_join_id],
                     ignore_index=True)
    links = _components(np.tile(pd.factorize(blocks)[0], 2), keys)[:len(frame)]
    return frame, d.nwcg_cause_classification.eq("Natural"), _partitions(links), {}


def _encode(frame, part, categorical):
    train = part == 0
    blocks, groups = [], []
    for j, field in enumerate(frame):
        values = frame[field]
        if field in categorical:
            values = values.astype("string").str.strip().str.casefold()
            counts = values[train].value_counts().sort_index()
            top = counts.sort_values(ascending=False, kind="stable").index[:categorical[field]]
            block = np.column_stack([values.eq(c).fillna(False).to_numpy(dtype=np.float64) for c in top])
        else:
            col = pd.to_numeric(values, errors="raise").to_numpy(dtype=np.float64, copy=True)
            col[np.isnan(col)] = np.nanmedian(col[train])
            block = col[:, None]
        blocks.append(block)
        groups.extend([j]*block.shape[1])
    matrix = np.ascontiguousarray(np.column_stack(blocks), dtype=np.float64)
    if matrix.shape[1] > 32 or not np.isfinite(matrix).all():
        raise ValueError("Invalid encoded matrix")
    return matrix, np.asarray(groups, dtype=np.int64)


def _keep(matrix, part):
    # Equal encoded profiles are kept only in the earliest partition in which
    # they appear. Preserve multiplicity within that partition.
    a = np.ascontiguousarray(matrix, dtype=np.float64)
    a[a == 0.] = 0.
    key = a.view(np.dtype((np.void, a.strides[0]))).ravel()
    _, ids = np.unique(key, return_inverse=True)
    earliest = np.full(len(a), 3, dtype=np.int64)
    np.minimum.at(earliest, ids, part)
    return part == earliest[ids]


def _raw(name):
    return dict(cfs2017=_cfs, chifood=_chicago, beijing=_beijing, fpafod=_fires)[name]()


def _prepare(frame, label, part, categorical):
    y = np.asarray(label, dtype=np.int64)
    if (len(frame) > 300000 or len(frame) != len(y) or part.shape != y.shape
            or not np.array_equal(np.unique(part), [0, 1, 2])):
        raise ValueError("Invalid panel or partitions")
    matrix, groups = _encode(frame, part, categorical)
    keep = _keep(matrix, part)
    fit = keep & (part < 2)
    test = keep & (part == 2)
    tr, val = [np.flatnonzero(part[fit] == k).astype(np.int64) for k in (0, 1)]
    if any(not np.array_equal(np.unique(y[keep & (part == k)]), [0, 1]) for k in range(3)):
        raise ValueError("Missing class in partition")
    return matrix[fit], y[fit], matrix[test], y[test], tr, val, groups


def load(name):
    """Return x, y, test, yt, tr, val, groups. The inner indices refer to x."""
    return _prepare(*_raw(name))
