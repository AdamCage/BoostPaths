"""182 US panel. Classify real objects from nine separate public collections."""
from hashlib import sha256
from pathlib import Path
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

SEED = 182011
CACHE = Path("outputs/field182/us")
SOURCES = {
    "erate.csv": (
        "https://datahub.usac.org/resource/9s6i-myen.csv?$select=application_number,epc_organization_id,org_state,chosen_category_of_service,latitude,longitude,full_time_students,is_urban&$where=funding_year='2024'%20and%20form_version='Original'%20and%20organization_entity_type_name='School%20District'%20and%20is_certified_in_window='In%20Window'&$order=application_number&$limit=35000",
        "337d7e43b2dbb354e78a675a42f72e337113f8bd2992899c1abb4c211a2b03f8"),
    "bls22.csv": (
        "https://data.bls.gov/cew/data/api/2022/a/industry/10.csv",
        "9a95487df1dd1ded3f2dc712b5d19747e2aacfc30102869cd3a0b985501e739a"),
    "bls24.csv": (
        "https://data.bls.gov/cew/data/api/2024/a/industry/10.csv",
        "e73da8f6b2b415180b1910351327faa51183589021357535fd880f8761e12a12"),
    "sales.csv": (
        "https://data.montgomerycountymd.gov/resource/v76h-r7br.csv?$select=calendar_year,cal_month_num,supplier,item_code,item_type,rtl_sales,rtl_transfers,whs_sales&$where=calendar_year='2019'%20and%20cal_month_num%20in%20('7','8','9','10')&$order=cal_month_num,item_code,supplier,:id&$limit=80000",
        "7a40c37eec2240cb9bec24cae9a24f019fcd2a67ae9745e3cf1de94077b63863"),
    "patrol.csv": (
        "https://data.cityofnewyork.us/resource/jzhd-m6uv.csv?$select=inspection_number,date_of_occurrence,business_unique_id,business_category,inspection_type,inspection_status,bbl,latitude,longitude&$where=inspection_type='Patrol'%20and%20business_category%20in%20('Grocery-Retail%20-%20808','Supermarket%20-%20819','Retail%20Laundry','Misc%20Non-Food%20Retail%20-%20817','Wearing%20Apparel%20-%20450','Electronic%20Store%20-%20001')%20and%20date_of_occurrence%20between%20'2024-01-01'%20and%20'2024-12-31'&$order=inspection_number&$limit=35000",
        "c1420ea512c27448c74773781be20d49935fb245886a35453a6af292129a876d"),
    "monitor.csv": (
        "https://data.energystar.gov/resource/qbg3-d468.csv?$select=pd_id,energy_star_partner,brand_name,model_number,display_type,total_native_resolution,screen_size_inches,screen_area_square_inches,maximum_luminance_candelas,usb_c_with_power_delivery,date_certified,markets,high_dynamic_range_hdr&$order=pd_id&$limit=50000",
        "959d1eaf9d76f8240aa9ee262fd732c461ffe0c5a11c1653e8fc00701fddfffd"),
    "nywell.csv": (
        "https://data.ny.gov/resource/szye-wmt3.csv?$select=api_well_number,county_code,api_hole_number,well_type,date_spudded,elevation_ft,surface_latitude,surface_longitude,sidetrack,completion&$order=api_well_number&$limit=150000",
        "1604d48af0b0a29202a2d6028b99f1318d63985f9de4c0a186a0526dd922d710"),
    "seattle.csv": (
        "https://data.seattle.gov/resource/teqw-tu6e.csv?$select=osebuildingid,taxparcelidentificationnumber,latitude,longitude,yearbuilt,numberoffloors,numberofbuildings,propertygfatotal,propertygfaparking,naturalgas_therms,compliancestatus,complianceissue&$where=datayear='2023'&$order=osebuildingid&$limit=20000",
        "68588a8e60d58b9fc779b0391db072401123a9aa5dc36a873987976017235a8a"),
    "fta.csv": (
        "https://data.transportation.gov/resource/ifzt-j53d.csv?$select=ntd_id,revenue_vehicle_inventory,agency_fleet_id,total_fleet_vehicles,manufacture_year,vehicle_length,seating_capacity,standing_capacity,vehicle_type,fuel_type&$where=vehicle_type='Bus'&$order=ntd_id,revenue_vehicle_inventory,agency_fleet_id,:id&$limit=35000",
        "c2f662bf2fb1d38583f033a3a19b14c2747e3c728e7922f326d28fc511aa384c"),
    "pls22.zip": (
        "https://www.imls.gov/sites/default/files/2024-06/pls_fy2022_csv.zip",
        "ca1d3ebd287c9760b3740d23581ca98b234b52ec5c7023bf5ba57aab7dc93bdf"),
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


def _erate():
    d = pd.read_csv(_source("erate.csv"))
    _unique(d, "application_number")
    category2 = d.loc[d.chosen_category_of_service == "Category2", "epc_organization_id"]
    # One original Category One form per district. No costs, discounts or award status.
    d = d[d.chosen_category_of_service == "Category1"].drop_duplicates("epc_organization_id")
    d = d[(d.full_time_students > 0) & d.is_urban.isin(["Urban", "Rural"])].dropna().copy()
    d["urban"] = (d.is_urban == "Urban").astype(int)
    fields = ["latitude", "longitude", "full_time_students", "urban"]
    return d[fields], d.epc_organization_id.isin(category2), d.org_state, None


def _growth():
    # 2022 county characteristics vs 2023 to 2024 employment growth.
    def counties(year):
        d = pd.read_csv(_source(f"bls{year}.csv"), dtype={"area_fips": str})
        keep = ((d.agglvl_code == 70) & (d.own_code == 0) & (d.year == 2000 + year)
                & d.area_fips.str.fullmatch("[0-9]{5}")
                & (d.area_fips.str[:2] <= "56") & ~d.area_fips.str.endswith("999")
                & d.disclosure_code.isna() & d.oty_disclosure_code.isna())
        _unique(d.loc[keep], "area_fips")
        return d[keep].set_index("area_fips")

    fields = ["annual_avg_estabs", "annual_avg_emplvl", "avg_annual_pay",
              "oty_annual_avg_estabs_pct_chg", "oty_annual_avg_emplvl_pct_chg",
              "oty_avg_annual_pay_pct_chg"]
    past, future = counties(22), counties(24)
    d = past[fields].join(future[["oty_annual_avg_emplvl_chg"]], how="inner").dropna()
    return d[fields], d.oty_annual_avg_emplvl_chg > 0, d.index.str[:2], None


def _restock():
    d = pd.read_csv(_source("sales.csv"), dtype={"item_code": str})
    d = d[d.item_type.isin(["WINE", "LIQUOR", "BEER"])].dropna()
    _unique(d, "item_code", "cal_month_num")
    # Condition on reporting all four months under a single supplier/product class.
    fields = ["rtl_sales", "rtl_transfers", "whs_sales"]
    rows = (d.set_index(["item_code", "supplier", "item_type", "cal_month_num"])[fields]
            .unstack().dropna())
    features = rows.loc[:, [(f, m) for f in fields for m in (7, 8, 9)]].copy()
    features.columns = [f"{f}_{m}" for f, m in features.columns]
    features["item_type"] = rows.index.get_level_values("item_type")
    return (features, rows["rtl_transfers", 10] > 0, rows.index.get_level_values("supplier"),
            np.repeat([0, 1, 2, 3], [3, 3, 3, 1]))


def _patrol():
    d = pd.read_csv(_source("patrol.csv"))
    _unique(d, "inspection_number")
    d = d[d.inspection_type == "Patrol"].sort_values(["date_of_occurrence", "inspection_number"])
    d = d.dropna(subset=["business_unique_id"]).drop_duplicates("business_unique_id")
    d = d[d.inspection_status.isin(["Violation Issued", "No Violation Issued"])
          & d.latitude.between(40, 41) & d.longitude.between(-75, -73) & (d.bbl > 0)]
    d = d.drop_duplicates("bbl").copy()
    when = pd.to_datetime(d.date_of_occurrence)
    d["day"] = when.dt.day_of_year
    d["weekday"] = when.dt.day_of_week
    fields = ["latitude", "longitude", "business_category", "day", "weekday"]
    return d[fields], d.inspection_status == "Violation Issued", _grid(d, 100), [0, 1, 2, 3, 3]


def _usbpower():
    d = pd.read_csv(_source("monitor.csv"))
    _unique(d, "pd_id")
    d = d[d.markets.str.contains("United States", na=False)
          & d.usb_c_with_power_delivery.isin(["Yes", "No"])].dropna(
              subset=["brand_name", "energy_star_partner", "model_number"]).copy()
    # Multiple partners can register the same brand. Exclude all shared brands.
    d["brand"] = d.brand_name.str.casefold().str.strip()
    d["model"] = d.model_number.str.casefold().str.strip()
    d["partner"] = d.energy_star_partner.str.casefold().str.strip()
    d = d[d.groupby("brand").partner.transform("nunique") == 1]
    d = d.sort_values(["date_certified", "pd_id"]).drop_duplicates(["brand", "model"]).copy()
    d["date"] = (pd.to_datetime(d.date_certified) - pd.Timestamp("2000-01-01")).dt.days
    fields = ["screen_size_inches", "total_native_resolution", "maximum_luminance_candelas",
              "date", "display_type"]
    return d[fields], d.usb_c_with_power_delivery == "Yes", d.partner, None


def _wellkind():
    d = pd.read_csv(_source("nywell.csv")).rename(
        columns={"surface_latitude": "latitude", "surface_longitude": "longitude"})
    _unique(d, "api_well_number")
    d = d[(d.sidetrack == 0) & (d.completion == 0) & d.well_type.isin(["GD", "OD"])].dropna()
    _unique(d, "county_code", "api_hole_number")
    d = d[~d.duplicated(["latitude", "longitude"], keep=False)].copy()
    d["year"] = d.date_spudded.str[:4].astype(int)
    return d[["latitude", "longitude", "elevation_ft", "year"]], d.well_type == "GD", _grid(d, 10), None


def _parkarea():
    d = pd.read_csv(_source("seattle.csv"))
    _unique(d, "osebuildingid")
    d = d[(d.compliancestatus == "Compliant") & (d.yearbuilt <= 2023)
          & (d.numberofbuildings > 0) & (d.numberoffloors > 0) & (d.propertygfaparking >= 0)
          & (d.taxparcelidentificationnumber > 0)]
    d = d[~d.duplicated("taxparcelidentificationnumber", keep=False)
          & ~d.duplicated(["latitude", "longitude"], keep=False)]
    fields = ["latitude", "longitude", "yearbuilt", "numberoffloors", "numberofbuildings"]
    return d[fields], d.propertygfaparking > 0, _grid(d, 100), None


def _busfuel():
    d = pd.read_csv(_source("fta.csv"), dtype={"ntd_id": str})
    _unique(d, "revenue_vehicle_inventory")
    fields = ["total_fleet_vehicles", "manufacture_year", "vehicle_length",
              "seating_capacity", "standing_capacity"]
    d = d[(d.vehicle_type == "Bus") & (d.fuel_type != "Other") & (d.vehicle_length > 0)
          & (d.seating_capacity > 0) & (d.standing_capacity >= 0)
          & (d.total_fleet_vehicles > 0) & (d.manufacture_year <= 2025)].dropna(
              subset=fields + ["ntd_id", "fuel_type"])
    return d[fields], d.fuel_type == "Diesel Fuel", d.ntd_id, None


def _overdue():
    labels = {"POPU_LSA": "F_POPLSA", "BKVOL": "F_BKVOL", "HRS_OPEN": "F_HRS_OP",
              "TOTSTAFF": "F_TOTSTF", "BRANLIB": "F_BRLIB", "PRMATEXP": "F_PRMATX"}
    fields = list(labels)
    with ZipFile(_source("pls22.zip")) as archive:
        with archive.open("PLS_FY2022 PUD_CSV/PLS_FY22_AE_pud22i.csv") as f:
            d = pd.read_csv(f, encoding="latin1", usecols=[
                "FSCSKEY", "STABR", "ODFINE", "C_FSCS", *fields, *labels.values()])
    _unique(d, "FSCSKEY")
    d = d[d.ODFINE.isin(["Y", "N"]) & (d.C_FSCS == "Y") & (d[fields] >= 0).all(axis=1)
          & (d[list(labels.values())] == "R_22").all(axis=1)]
    return d[fields], d.ODFINE == "Y", d.STABR, None


_BUILDERS = {f.__name__[1:]: f for f in (
    _growth, _restock, _patrol, _usbpower, _wellkind, _parkarea, _busfuel, _overdue, _erate)}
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
    return np.sort(rows[:30000] if len(rows) > 35000 else rows)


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
    if (not 1500 <= len(x) <= 35000 or not 4 <= groups.max() + 1 <= 32 or x.shape[1] > 80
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
