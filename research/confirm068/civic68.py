"""Source-only reconstruction for two fixed waves of 068 US civic tasks."""

import argparse
import csv
import io
import re
import time
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / "outputs/confirm068/civic"
TASKS = (
    "ctbore",
    "camsun",
    "codam",
    "cocare",
    "pafood",
    "brlamp",
    "mdcable",
    "atxplate",
    "vtthunder",
    "nyfare",
    "nyfield",
    "nycrane",
    "pacare",
    "cosnap",
    "nydine",
    "nyjobs",
    "somtransit",
    "brorder",
    "ormeeting",
    "camroof",
    "nyhousing",
    "atxcredit",
    "nygarden",
    "nyshore",
)
STREAM = 680117
STATS = HERE / "civic_stats.csv"
BIT = {"1": 1, "0": 0, "true": 1, "false": 0, "y": 1, "n": 0, "yes": 1, "no": 0}
PAIR = {
    "nyjobs": {"f": 1, "p": 0},
    "nyhousing": {"new construction": 1, "preservation": 0},
    "brorder": {"p": 1, "c": 0},
    "mdcable": {"1": 1, "0": 0},
}
MISSING = {
    "",
    "n/a",
    "na",
    "not applicable",
    "unknown",
    "null",
    "not available",
    "prefer not to answer",
}


def _previous():
    root = HERE.parent
    files = [
        root / "development-registry.csv",
        root / "maxbias/novel_sources.json",
        root / "auto064/public_sources.py",
    ]
    for stem in (
        "auto064/further",
        "auto064/third",
        "decision065/panel",
        "signal066/panel",
        "explore067/source",
    ):
        for suffix in ("stats", "links" if stem.endswith("source") else "sources"):
            files.append(root / f"{stem}_{suffix}.csv")
    hashes = set()
    for path in files:
        hashes.update(re.findall("[0-9a-f]{64}", path.read_text("utf8").lower()))
    return hashes


def _fetch(rec):
    path = CACHE / (rec["task"] + ".csv")
    if path.exists():
        body = path.read_bytes()
    else:
        for i in range(3):
            try:
                with urlopen(rec["url"], timeout=90) as stream:
                    body = stream.read()
                break
            except OSError:
                if i == 2:
                    raise
                time.sleep(2**i)
    if sha256(body).hexdigest() != rec["sha256"] or len(body) != int(rec["bytes"]):
        raise ValueError(f"{path.name} differs from first 068 response")
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=CACHE, delete=False) as tmp:
            tmp.write(body)
        Path(tmp.name).replace(path)
    frame = pd.read_csv(io.BytesIO(body), dtype="string", keep_default_na=False)
    cols = rec["url"].split("$select=")[1].split("&")[0].split(",")
    if rec["task"] == "ormeeting" and frame.columns.tolist() == [
        "Agency, Board, Commission, Branch",
        "Start Date & Time",
        "End Date & Time",
        "Webinar/Webcast?",
    ]:
        frame.columns = cols
    if frame.columns.tolist() != cols:
        raise ValueError("Unexpected projection")
    return frame.apply(lambda c: c.str.strip().str.lower()).replace(
        dict.fromkeys(MISSING, pd.NA)
    )


def _priority(d, keys, i=None, k=2):
    names = keys.split()
    d = d.dropna(subset=names)
    if i is None:
        return d[~d.duplicated(names, keep=False)].copy()
    order = np.random.default_rng([STREAM, i, k]).permutation(len(d))
    return d.iloc[order].drop_duplicates(names).sort_index().copy()


def _date(d, name, weekday=False):
    form = "%m/%d/%Y %I:%M:%S %p" if name == "start_date_time" else "ISO8601"
    a = pd.to_datetime(d[name].str.upper(), format=form, errors="coerce")
    d["yr"] = a.dt.year
    d["month"] = a.dt.month
    if weekday:
        d["weekday"] = a.dt.day_of_week
    return a


def _raw(i, name, d):
    """Filter primary keys before inspecting responses and selecting complete cases."""
    target = d.columns[-1]
    numeric = categorical = positive = ""
    if name == "ctbore":
        d = _priority(_priority(d, "dcpboringid"), "dcpreportid", i)
        _date(d, "date_of_boringabandonment")
        positive = "depth_of_well casing_length casing_diameter"
        numeric = "yr month " + positive
        categorical = "use_of_well"
    elif name == "camsun":
        d = _priority(_priority(d, "id"), "mbl", i)
        _date(d, "applicant_submit_date")
        positive = "photovoltaic_panel_count"
        numeric = "yr month photovoltaic_panel_count total_cost"
        categorical = "building_use"
    elif name == "codam":
        d = _priority(_priority(d, "damid"), "latdecdeg longdecdeg", i)
        positive = "dam_length dam_height"
        numeric = (
            "year_completed latdecdeg longdecdeg dam_height dam_length normal_storage"
        )
        categorical = "div"
    elif name == "cocare":
        d = _priority(d, "provider_id")
        d["zip"] = d["zip"].str.extract(r"^(\d{5})(?:-\d{4})?$", expand=False)
        numeric = positive = "total_licensed_capacity"
        categorical = "provider_service_type county zip"
    elif name == "pafood":
        d["inspection_date"] = d["inspection_date"].str[:10]
        d = _priority(d, "address zip_code inspection_date")
        d = (
            d.sort_values("inspection_date", kind="stable")
            .drop_duplicates(["address", "zip_code"])
            .sort_index()
            .copy()
        )
        _date(d, "inspection_date", True)
        numeric = "yr month weekday"
        categorical = "county_name inspection_reason_type zip_code"
    elif name == "brlamp":
        d = _priority(_priority(d, "id"), "latitude longitude", i)
        numeric = "latitude longitude elevation"
        categorical = "direction sideofroad poletype"
    elif name == "mdcable":
        d["date_of_complaint"] = d["date_of_complaint"].str[:10]
        d = _priority(d, "date_of_complaint zip cable_provider city")
        _date(d, "date_of_complaint", True)
        numeric = "yr month weekday"
        categorical = "zip cable_provider"
    elif name == "atxplate":
        d = _priority(_priority(d, "signal_id"), "atd_location_id", i)
        d[["lng", "lat"]] = d["location"].str.extract(r"point\s*\(([^ ]+) ([^\)]+)\)")
        _date(d, "turn_on_date")
        numeric = "lng lat yr month"
        categorical = "signal_type control"
    elif name == "vtthunder":
        d["date"] = d["date"].str[:10]
        d = _priority(d, "date")
        _date(d, "date")
        numeric = "yr month percipitation_in max_temp_f min_temp_f ave_wind_spd_mph"
    elif name == "nyfare":
        d = _priority(d, "submitted_at")
        categorical = "subway_line_used_most_often use_of_subway_frequency primary_use_of_subway average_length_subway_ride collection_method"
    elif name == "nyfield":
        d = _priority(
            _priority(d[d.featurestatus.eq("active")], "system"), "gispropnum", i
        )
        numeric = positive = "starea stlength"
        categorical = "borough primary_sport surface_type"
    elif name == "nycrane":
        d = _priority(_priority(d, "ahv_permit_number"), "bin", i)
        _date(d, "variance_start_date_time", True)
        numeric = "latitude longitude yr month weekday"
        categorical = "borough variancetype"
    elif name == "pacare":
        d = _priority(_priority(d, "mpi_id mpi_location_id"), "mpi_id", i)
        _date(d, "license_issue_date")
        positive = "capacity"
        numeric = "yr month capacity"
        categorical = "facility_county provider_type"
    elif name == "cosnap":
        d = _priority(_priority(d, "objectid"), "point_x point_y", i)
        numeric = "point_x point_y"
        categorical = "store_type"
    elif name == "nydine":
        d = d[d.seatingchoice.str.contains("sidewalk", na=False)].copy()
        d["inspectedon"] = d.inspectedon.str[:10]
        d = _priority(d, "restaurantinspectionid inspectedon")
        d = (
            d.sort_values("inspectedon", kind="stable")
            .drop_duplicates("restaurantinspectionid")
            .sort_index()
        )
        d = _priority(d, "bin", i)
        _date(d, "inspectedon", True)
        numeric = "latitude longitude yr month weekday"
        categorical = "borough seatingchoice"
    elif name == "nyjobs":
        d = _priority(_priority(d, "job_id posting_type"), "job_id", i)
        _date(d, "posting_date")
        numeric = "number_of_positions yr month"
        positive = "number_of_positions"
        categorical = "agency title_classification career_level"
    elif name == "somtransit":
        d = _priority(d[d.year.eq("2025")], "id")
        categorical = "survey_language survey_method age housing_status tenure household_size cars"
    elif name == "brorder":
        d = _priority(d[d.record_type.eq("h")], "source_document")
        _date(d, "input_date")
        numeric = "yr month total_amount total_items"
        positive = "total_items"
        categorical = "dept_num"
    elif name == "ormeeting":
        d = _priority(d, "agency start_date_time")
        a = _date(d, "start_date_time", True)
        d["hour"] = a.dt.hour
        d["duration"] = (
            pd.to_datetime(
                d.end_date_time.str.upper(),
                format="%m/%d/%Y %I:%M:%S %p",
                errors="coerce",
            )
            - a
        ).dt.total_seconds() / 60
        numeric = "yr month weekday hour duration"
        positive = "duration"
        categorical = "agency"
    elif name == "camroof":
        d = _priority(_priority(d, "id"), "mbl", i)
        _date(d, "applicant_submit_date")
        numeric = "building_cost yr month"
        categorical = "building_use construction_type"
    elif name == "nyhousing":
        d = _priority(
            _priority(_priority(d, "building_id project_id"), "building_id", i),
            "project_id",
            i,
            3,
        )
        _date(d, "project_start_date")
        numeric = "latitude longitude total_units yr month"
        positive = "total_units"
        categorical = "borough"
    elif name == "atxcredit":
        d = _priority(_priority(d, "project_id"), "parcel_id", i)
        _date(d, "affordability_start_date")
        numeric = "total_units yr month"
        positive = "total_units"
        categorical = "housing_tenure development_type"
    elif name == "nygarden":
        d = _priority(_priority(d, "inspectionid"), "parksid", i)
        numeric = "totalfencelength totalsidewalkarea totalsidewalklength rainharvesting openlawnorcommunalarea pavedarea"
        for col in numeric.split()[-3:]:
            d[col] = d[col].map(BIT)
    elif name == "nyshore":
        d = _priority(_priority(d[d.retired.eq("false")], "objectid"), "gispropnum", i)
        _date(d, "acquisitiondate")
        numeric = "yr month acres"
        categorical = "borough class"
    else:
        raise ValueError(name)
    levels = PAIR.get(name, BIT)
    interesting = set(d[target].dropna()) - levels.keys()
    eligible = len(d)
    if interesting:
        return eligible, "invalid_label", None, None
    d[target] = d[target].map(levels)
    nums, cats = numeric.split(), categorical.split()
    d = d[[target, *nums, *cats]].copy()
    for col in nums:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    for col in positive.split():
        d = d[d[col].gt(0)]
    if name == "codam":
        d = d[d.year_completed.between(1700, 2026)]
    if name == "vtthunder":
        d = d[d.percipitation_in.ge(0) & d.ave_wind_spd_mph.ge(0)]
    d = d.dropna()
    if not len(d):
        return eligible, "empty", None, None
    y = d.pop(target).to_numpy(dtype=np.int64)
    parts = [d[nums].to_numpy(dtype=np.float64)]
    for col in cats:
        for value in sorted(d[col].unique()):
            parts.append(d[col].eq(value).to_numpy(dtype=np.float64))
    x = np.column_stack(parts)
    if not np.isfinite(x).all():
        raise ValueError(name)
    x[x == 0] = 0
    return eligible, "", np.ascontiguousarray(x[:, np.ptp(x, axis=0) > 0]), y


def _separates(x, y):
    if np.unique(y).size < 2:
        return True
    a, b = x[y == 0], x[y == 1]
    return bool(((a.max(0) < b.min(0)) | (b.max(0) < a.min(0))).any())


def _digest(x, y):
    return sha256(x.astype("<f8").tobytes() + y.astype("i1").tobytes()).hexdigest()


def _screen(i, row, d, prior):
    name = row["task"]
    eligible, reason, x, y = _raw(i, name, d)
    record = {
        "task": name,
        "wave": row["wave"],
        "family": row["family"],
        "portal": row["url"].split("/")[2],
        "raw": len(d),
        "at_limit": int(len(d) == int(row["url"].split("$limit=")[-1].split("&")[0])),
        "eligible": eligible,
        "status": reason,
    }
    if reason:
        return record, None
    n, p = x.shape
    before = _separates(x, y)
    order = np.random.default_rng([STREAM, i, 0]).permutation(n)
    as_bytes = x.view(np.dtype((np.void, x.itemsize * p))).ravel()
    _, first, group, size = np.unique(
        as_bytes[order], return_index=True, return_inverse=True, return_counts=True
    )
    count = np.bincount(group.ravel(), weights=y[order])
    keep = np.sort(order[first])
    if len(keep) > 3000:
        keep = np.sort(
            np.random.default_rng([STREAM, i, 1]).choice(keep, 3000, replace=False)
        )
    left = np.ascontiguousarray(x[keep])
    labels = np.ascontiguousarray(y[keep])
    after = _separates(left, labels)
    minor = min(int(labels.sum()), len(keep) - int(labels.sum()))
    checksum = _digest(left, labels)
    failed = [
        label
        for label, bad in [
            (
                "invalid_use_field",
                name == "ctbore"
                and d["use_of_well"].dropna().str.fullmatch(r"\d{2}/\d{2}/\d{4}").all(),
            ),
            ("single_class", np.unique(y).size < 2),
            ("separation", before or after),
            ("size", len(keep) < 256),
            ("columns", not 2 <= p <= 600),
            ("compression", len(first) * 5 < n),
            ("minority", minor < 20 or 20 * minor < len(keep)),
            ("duplicate", row["sha256"] in prior or checksum in prior),
        ]
        if bad
    ]
    record.update(
        complete=n,
        unique=len(first),
        conflicts=int(((count > 0) & (count < size)).sum()),
        n=len(keep),
        p=p,
        ones=int(labels.sum()),
        sensitive=int(5 * len(first) < 4 * n),
        high=int(p > 64),
        before=int(before),
        after=int(after),
        status="+".join(failed) or "include",
        sha256=checksum,
    )
    record["technical"] = record["status"]
    if name in {"camsun", "camroof"}:
        failed.append("prior_overlap_unresolved")
        record["status"] = "+".join(failed)
    prior.update([row["sha256"], checksum])
    return record, None if failed else (name, left, labels)


def _collect():
    with (HERE / "civic_sources.csv").open("r", encoding="utf-8", newline="") as src:
        sources = list(csv.DictReader(src))
    if tuple(r["task"] for r in sources) != TASKS:
        raise ValueError("Wrong wave order")
    prior = _previous()
    tables = []
    output = io.StringIO()
    fields = [
        "task",
        "wave",
        "family",
        "portal",
        "raw",
        "at_limit",
        "eligible",
        "complete",
        "unique",
        "conflicts",
        "n",
        "p",
        "ones",
        "sensitive",
        "high",
        "before",
        "after",
        "technical",
        "status",
        "sha256",
    ]
    writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for i, rec in enumerate(sources, 1):
        stat, table = _screen(i, rec, _fetch(rec), prior)
        stat.setdefault("technical", stat["status"])
        writer.writerow(stat)
        if table is not None:
            tables.append(table)
    return tables, output.getvalue()


def panels():
    """Verify all 24 sources. Return the admitted C-contiguous matrices only."""
    tables, stats = _collect()
    if STATS.read_text("utf8") != stats:
        raise ValueError("Civic manifest mismatch")
    return tables


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--init", action="store_true", help="First screening only")
    if cli.parse_args().init:
        _, text = _collect()
        with STATS.open("x", encoding="utf8", newline="") as stream:
            stream.write(text)
    for task, x, y in panels():
        print(task, x.shape, int(y.sum()), _digest(x, y)[:12])
