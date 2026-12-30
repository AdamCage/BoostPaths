"""Panel 194, eight North American public collections. No estimators."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
import tempfile
from urllib.request import urlopen
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd

SEED = 194011
CACHE = Path("outputs/wide194/america")
SOURCES = {
    "apt.csv": (
        "https://ckan0.cf.opendata.inter.prod-toronto.ca/dataset/2b98b3f3-4f3a-42a4-a4e9-b44d3026595a/resource/97b8b7a4-baca-49c7-915d-335322dbcf95/download/apartment-building-registration-data.csv",
        "9ca50a07cd567d68a9b87ee4940066fb64b88c5e26a93a39d3ab1491b2a01e40",
    ),
    "food.zip": (
        "https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_sr_legacy_food_csv_2018-04.zip",
        "b80817294b8850530aaedf2e515c02593b1824f763a0ff356e5c2081643e6fd0",
    ),
    "market.zip": (
        "https://ers.usda.gov/media/5570/food-environment-atlas-csv-files.zip?v=74130",
        "99750f549a3dd84222934dae77767724968a86b36f2cf15b3985bb6f0e863b8d",
    ),
    "northern.csv": (
        "https://data.transportation.gov/resource/exgp-m9a9.csv?$select=IS_METRIC,STATE_CODE,COUNTY_CODE,SECTION_ID,LRS_ID,BEGIN_LRS,END_LRS,RURAL_URBAN,OWNERSHIP,TYPE_FACILITY,SECTION_LENGTH,AADT,THROUGH_LANES,PAVEMENT_TYPE,LANE_WIDTH,ACCESS_CONTROL,MEDIAN_WIDTH,SHOULDER_WIDTH_R,SHOULDER_WIDTH_L,TYPE_TERRAIN,SPEED_LIMIT,PERC_SINGLE_UNIT,PERC_COMBINATION,PEAK_LANES,AT_GRADE_SIGNAL,AT_GRADE_SIGNS&$where=STATE_CODE%20in%20('17','18','19','20','26','27','29','31','38','39','46','55','9','23','25','33','44','50','34','36','42')&$order=STATE_CODE,COUNTY_CODE,SECTION_ID,:id&$limit=45000",
        "051dca6219ba8a7e8de6e45efe3d9dbc86fc5615d872ae7f0eca681a35fba7f9",
    ),
    "pluto.csv": (
        "https://data.cityofnewyork.us/resource/64uk-42ks.csv?$select=borough,block,lot,landuse,lotarea,numbldgs,numfloors,lotfront,lotdepth,bldgfront,bldgdepth,irrlotcode,lottype,bsmtcode,yearbuilt,latitude,longitude,retailarea&$where=landuse='05'%20and%20numbldgs%3E0&$order=borough,block,lot&$limit=100000",
        "d03433fd1336b02e6306d92eab6dc6b147441ef8cb5c48455119fa86e3167b0a",
    ),
    "tri.csv": (
        "https://data.epa.gov/efservice/downloads/tri/mv_tri_basic_download/2023_US/csv",
        "a4cafb6f2c2fb2aae23e7eb75834e5df220eea3555c236e961cd32b6563918b8",
    ),
    "metro.csv": (
        "https://www2.census.gov/programs-surveys/bds/tables/time-series/2023/bds2023_msa_sec.csv",
        "69f2040952dc73d1c02cf8363e24d9b680f0f52dbee337a7b317f9ead5f494f9",
    ),
    "eia22.zip": (
        "https://www.eia.gov/electricity/data/eia861/archive/zip/f8612022.zip",
        "fe2530295d931c3bc2340918a389745c378e0e6dc960db7c6269b52a616247e0",
    ),
    "eia23.zip": (
        "https://www.eia.gov/electricity/data/eia861/archive/zip/f8612023.zip",
        "0acd67ab84cdaef09fd47b4449f2c944f8731c2b3c695ec3a97bb6c0690a4d61",
    ),
}


def _source(name):
    url, expected = SOURCES[name]
    path = CACHE / name
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        for i in range(3):
            try:
                with urlopen(url, timeout=90) as response:
                    body = response.read()
                break
            except OSError:
                if i == 2:
                    raise
        if sha256(body).hexdigest() != expected:
            raise ValueError(f"{name} upstream changed, recover SHA-256 {expected}")
        with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as out:
            out.write(body)
        Path(out.name).replace(path)
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Bad SHA-256 in cache for {name}")
    return path


def _unique(df, *keys):
    if df.duplicated(list(keys)).any() or df[list(keys)].isna().any().any():
        raise ValueError(f"Invalid record ID {keys}")


def _grid(df, scale):
    return np.floor(df[["latitude", "longitude"]].to_numpy() * scale).astype(np.int64)


def _suitepower():
    fields = (
        "YEAR_BUILT CONFIRMED_STOREYS CONFIRMED_UNITS NO_OF_ELEVATORS "
        "HEATING_TYPE WINDOW_TYPE PROPERTY_TYPE AIR_CONDITIONING_TYPE BALCONIES "
        "GARBAGE_CHUTES INTERCOM INDOOR_GARBAGE_STORAGE_AREA OUTDOOR_GARBAGE_STORAGE_AREA "
        "LAUNDRY_ROOM LOCKER_OR_STORAGE_ROOM VISITOR_PARKING HEATING_EQUIPMENT_STATUS"
    ).split()
    target = "SEPARATE_HYDRO_METER_EACH_UNIT"
    d = pd.read_csv(_source("apt.csv"), usecols=fields + [target, "PCODE", "SITE_ADDRESS"])
    d = d[~d.SITE_ADDRESS.str.upper().str.strip().duplicated(keep=False)].dropna()
    d = d[(d.CONFIRMED_STOREYS > 0) & (d.CONFIRMED_UNITS > 0) & d[target].isin(["YES", "NO"])]
    return d[fields], d[target].eq("YES"), d.PCODE, None


def _vegetable():
    nutrients = [1003, 1004, 1051, 1007, 1079, 1087, 1089, 1090, 1091, 1092,
                 1093, 1095, 1098, 1103, 1162]
    with ZipFile(_source("food.zip")) as archive:
        def table(name, columns):
            member, = [k for k in archive.namelist() if k.endswith("/" + name + ".csv")]
            with archive.open(member) as src:
                return pd.read_csv(src, usecols=columns)

        base = table("food", ["fdc_id", "description", "food_category_id"])
        data = table("food_nutrient", ["fdc_id", "nutrient_id", "amount"])
    _unique(base, "fdc_id")
    data = data[data.nutrient_id.isin(nutrients)]
    x = data.pivot(index="fdc_id", columns="nutrient_id", values="amount")[nutrients].dropna()
    d = base.set_index("fdc_id").loc[x.index].dropna()
    key = d.description.str.split(",").str[0].str.upper().str.strip()
    return x.loc[d.index], d.food_category_id.eq(11), key, None


def _farmmarket():
    fields = (
        "GROC16 CONVS16 WICS16 SNAPS17 FFR16 FSR16 DIRSALES_FARMS17 VEG_FARMS17 "
        "ORCHARD_FARMS17 BERRY_FARMS17 SLHOUSE17 GHVEG_FARMS17 AGRITRSM_OPS17"
    ).split()
    with ZipFile(_source("market.zip")) as archive:
        with archive.open("StateAndCountyData.csv") as handle:
            d = pd.read_csv(handle, dtype=str, usecols=["FIPS", "Variable_Code", "Value"])
    d = d[d.FIPS.str.fullmatch(r"\d{5}", na=False) & d.Variable_Code.isin(fields + ["FMRKT18"])]
    d = d.pivot(index="FIPS", columns="Variable_Code", values="Value")
    d = d.apply(pd.to_numeric, errors="coerce")
    d = d[(d >= 0).all(axis=1)]
    return d[fields], d.FMRKT18.gt(0), d.index.str[:2], None


def _rigid():
    fields = (
        "SECTION_LENGTH AADT THROUGH_LANES LANE_WIDTH MEDIAN_WIDTH SHOULDER_WIDTH_R "
        "SHOULDER_WIDTH_L SPEED_LIMIT PERC_SINGLE_UNIT PERC_COMBINATION PEAK_LANES "
        "AT_GRADE_SIGNAL AT_GRADE_SIGNS"
    ).split()
    cats = "RURAL_URBAN OWNERSHIP TYPE_FACILITY ACCESS_CONTROL TYPE_TERRAIN".split()
    d = pd.read_csv(_source("northern.csv"), dtype={"SECTION_ID": str, "LRS_ID": str})
    section = ["STATE_CODE", "COUNTY_CODE", "SECTION_ID"]
    route = ["STATE_CODE", "LRS_ID", "BEGIN_LRS", "END_LRS"]
    ambiguous = d.duplicated(section, keep=False) | (
        d.LRS_ID.notna() & (d.END_LRS > d.BEGIN_LRS) & d.duplicated(route, keep=False))
    d = d[~ambiguous & d.IS_METRIC.eq(0) & d.PAVEMENT_TYPE.isin([2, 3, 4, 5, 6])]
    d = d[(d[["SECTION_LENGTH", "AADT", "THROUGH_LANES", "LANE_WIDTH", "SPEED_LIMIT"]] > 0)
          .all(axis=1)].dropna(subset=fields + cats).copy()
    d[cats] = d[cats].astype(str)
    return d[fields + cats], d.PAVEMENT_TYPE.eq(5), d.STATE_CODE, None


def _retailspace():
    fields = (
        "latitude longitude lotarea numbldgs numfloors lotfront lotdepth bldgfront bldgdepth yearbuilt"
    ).split()
    cats = ["irrlotcode", "lottype", "bsmtcode"]
    d = pd.read_csv(_source("pluto.csv"))
    _unique(d, "borough", "block", "lot")
    d = d[d.landuse.eq(5) & d.retailarea.ge(0) & (d[fields[2:]] > 0).all(axis=1)].dropna().copy()
    d[cats] = d[cats].astype(str)
    return d[fields + cats], d.retailarea.gt(0), _grid(d, 100), None


def _recovery():
    # EPA column numbers. No totals containing recycling or transfers to recycling.
    amounts = [52, 53, 54, 56, 57, 59, 60, 61, 63, 64, 65, 67, 68, 98, 105]
    wanted = [2, 3, 8, 12, 13, 23, 50, 51, 95] + amounts
    d = pd.read_csv(_source("tri.csv"), encoding="latin1", usecols=[i-1 for i in wanted])
    d.columns = [int(c.split(".")[0]) for c in d.columns]
    d = d[d[50].eq("R") & d[51].eq("Pounds")]
    stable = [2, 8, 12, 13, 23]
    by_site = d.groupby(3)
    eligible = by_site[stable].nunique().eq(1).all(axis=1)
    values = by_site[amounts + [95]].sum(min_count=1)
    a = by_site[stable].first().join(values).loc[eligible].dropna()
    a = a[~a[2].duplicated(keep=False)]
    return a[[12, 13, 23] + amounts], a[95].gt(0), a[8], None


def _entries():
    keys = ["msa", "sector"]
    counts = (
        "firms estabs emp estabs_entry estabs_exit job_creation_births job_creation_continuers "
        "job_destruction_deaths job_destruction_continuers firmdeath_firms firmdeath_estabs firmdeath_emp"
    ).split()
    d = pd.read_csv(_source("metro.csv"), usecols=keys + counts + ["year"], dtype=str)
    d = d[d.year.isin(["2021", "2023"])].copy()
    _unique(d, "year", *keys)
    d[counts] = d[counts].apply(pd.to_numeric, errors="coerce")
    a = d[d.year == "2021"].set_index(keys)[counts]
    b = d[d.year == "2023"].set_index(keys)[["estabs_entry", "estabs_exit"]]
    data = a.join(b, how="inner", rsuffix="_future")
    data = data[(data >= 0).all(axis=1)].reset_index()
    y = data.estabs_entry_future.gt(data.estabs_exit_future)
    return data[["sector"] + counts], y, data.msa, None


def _sheet(book):
    """Read cached scalar values from a known sparse spreadsheet, no recalculation."""
    with ZipFile(BytesIO(book)) as z:
        strings = []
        if "xl/sharedStrings.xml" in z.namelist():
            strings = ["".join(el.itertext()) for el in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        rows = []
        with z.open("xl/worksheets/sheet1.xml") as src:
            for _, element in ET.iterparse(src):
                if not element.tag.endswith("}row"):
                    continue
                row = {}
                for c in element:
                    field = re.match(r"[A-Z]+", c.get("r", ""))
                    v = c.findtext("{*}v")
                    if v and field:
                        row[field.group(0)] = strings[int(v)] if c.get("t") == "s" else v
                if row:
                    rows.append(row)
                element.clear()
    return pd.DataFrame(rows)


def _gridmeters():
    keys = ["utility", "state", "ba"]
    measures = list("JKLMNOPQR")
    frames = []
    for year in ("2022", "2023"):
        with ZipFile(_source(f"eia{year[-2:]}.zip")) as z:
            s = _sheet(z.read(f"Sales_Ult_Cust_{year}.xlsx"))
            m = _sheet(z.read(f"Advanced_Meters_{year}.xlsx"))
        s = s[(s.A == year) & (s.F == "O") & (s.E == "Bundled")]
        s = s.rename(columns={"B": "utility", "G": "state", "I": "ba", "H": "ownership"})
        m = m[m.A == year].rename(columns={"B": "utility", "F": "state", "G": "ba", "Q": "ami"})
        s = s[keys + ["ownership"] + measures].drop_duplicates(keys, keep=False)
        m = m[keys + ["ami"]].drop_duplicates(keys, keep=False)
        a = s.merge(m, on=keys, validate="one_to_one")
        a[measures + ["ami"]] = a[measures + ["ami"]].apply(pd.to_numeric, errors="coerce")
        a["year"] = int(year)
        frames.append(a.dropna())
    d = pd.concat(frames, ignore_index=True)
    d = d[(d[measures + ["ami"]] >= 0).all(axis=1)]
    return d[["year", "ownership"] + measures], d.ami.gt(0), d.utility, None


_BUILDERS = {f.__name__[1:]: f for f in (
    _suitepower, _vegetable, _farmmarket, _rigid, _retailspace, _recovery, _entries, _gridmeters,
)}
TASKS = tuple(_BUILDERS)


def _partition(keys):
    """Choose whole groups for outer test, then inner validation, without labels."""
    rng = np.random.default_rng(SEED)

    def holdout(blocks):
        _, ix, counts = np.unique(blocks, return_inverse=True, return_counts=True, axis=0)
        if len(counts) < 2:
            raise ValueError("Insufficient independent blocks")
        order = rng.permutation(len(counts))
        split = 1 + np.argmin(np.abs(counts[order].cumsum()[:-1] * 5 - len(blocks)))
        return np.isin(ix.reshape(-1), order[:split])

    test = holdout(keys)
    folds = 2 * test.astype(np.int64)
    folds[~test] = holdout(keys[~test])
    return folds


def _representatives(frame):
    order = np.random.default_rng(SEED).permutation(len(frame))
    rows = order[~frame.iloc[order].duplicated().to_numpy()]
    return np.sort(rows[:30000] if len(rows) > 40000 else rows)


def _encode(frame, fields, inner):
    """One-hot vocabulary comes solely from the inner training rows."""
    xs, groups = [], []
    for field, column in zip(fields, frame.columns, strict=True):
        values = frame[column]
        if pd.api.types.is_numeric_dtype(values):
            matrix = values.to_numpy(dtype=np.float64)[:, None]
        else:
            levels = np.unique(values.to_numpy(dtype=str)[inner])
            matrix = (values.to_numpy(dtype=str)[:, None] == levels).astype(np.float64)
        xs.append(matrix)
        groups.extend([field] * matrix.shape[1])
    return np.hstack(xs), np.asarray(groups, dtype=np.int64)


def _prepare(frame, label, keys, fields):
    if (frame.isna().any().any() or label.isna().any() or pd.isna(keys).any()
            or not frame.index.equals(label.index) or len(frame) != len(keys)):
        raise ValueError("Missing or misaligned observations")
    if fields is None:
        fields = np.arange(frame.shape[1])
    blocks = np.asarray(keys)
    if blocks.dtype == object:
        blocks = blocks.astype(str)
    rows = _representatives(frame)
    folds = _partition(blocks[rows])
    x, groups = _encode(frame.iloc[rows], fields, folds == 0)
    y = label.to_numpy(dtype=np.int64)[rows]
    if (not 1800 <= len(x) <= 40000 or not 8 <= groups.max() + 1 <= 32 or x.shape[1] > 96
            or not np.array_equal(np.unique(groups), np.arange(groups.max()+1))
            or not np.isfinite(x).all() or len(np.unique(x, axis=0)) != len(x)
            or any(not np.array_equal(np.unique(y[folds == k]), [0, 1]) for k in range(3))):
        raise ValueError("Invalid shape, classes or duplicate profiles")
    test = folds == 2
    tr, val = (np.flatnonzero(folds[~test] == k).astype(np.int64) for k in (0, 1))
    return x[~test], y[~test], x[test], y[test], tr, val, groups


def load(name):
    if name not in _BUILDERS:
        raise ValueError(f"Unknown task {name}")
    return _prepare(*_BUILDERS[name]())
