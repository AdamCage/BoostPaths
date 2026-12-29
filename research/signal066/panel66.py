"""Reproduce the 066 applied-source panel and verify each input and matrix."""

import argparse
import csv
import sys
import time
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = ROOT / "outputs" / "signal066" / "panel"
sys.path[:0] = [str(ROOT / "src"), str(HERE.parent / "auto064")]
from third64 import _seen as _earlier

from boostpaths.development_registry import blocked_families, read

STREAM = 660117
TASKS = (
    "penguins",
    "portal",
    "weather",
    "squirrels",
    "nytrees",
    "cps",
    "laarts",
    "kcata",
    "brcrash",
    "austree",
    "camperm",
    "winnipeg",
    "waev",
    "fulton",
    "ctess",
)
EXCLUDE = {"kcata": "ambiguous_routes", "fulton": "current_violation"}
BOOLEAN = ("false", "true")


def _csv(path):
    with path.open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def _file(row):
    path = CACHE / (row["task"] + ".csv")
    if path.exists():
        if sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"{path.name} differs from the frozen source")
        return path
    CACHE.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with urlopen(row["url"], timeout=120) as src:
                body = src.read()
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    if sha256(body).hexdigest() != row["sha256"]:
        raise ValueError(
            f"{path.name} updated upstream. Copy the original 066 snapshot to {CACHE}."
        )
    with NamedTemporaryFile(dir=CACHE, delete=False) as out:
        out.write(body)
    Path(out.name).replace(path)
    return path


def _prior():
    seen = _earlier()
    for part, stem in (("auto064", "third"), ("decision065", "panel")):
        for suffix in ("sources", "stats"):
            for row in _csv(HERE.parent / part / f"{stem}_{suffix}.csv"):
                for key in (
                    "task",
                    "name",
                    "title",
                    "card",
                    "source",
                    "url",
                    "doi",
                    "sha256",
                ):
                    value = row.get(key, "").casefold()
                    if value:
                        seen.update([value, value.rsplit("/", 1)[-1]])
    return seen


def _one(d, keys, i=None, k=2):
    """Keep distinct keys only, or one random representative when i is set."""
    keys = keys.split()
    d = d.dropna(subset=keys)
    if i is None:
        return d[~d.duplicated(keys, keep=False)].copy()
    perm = np.random.default_rng([STREAM, i, k]).permutation(len(d))
    return d.iloc[perm].drop_duplicates(keys).sort_index().copy()


def _encode(d, target, num="", cat="", flags="", levels=BOOLEAN):
    num, cat, flags = num.split(), cat.split(), flags.split()
    if len(set(num + cat + flags + [target])) != len(num + cat + flags) + 1:
        raise ValueError("Repeated field or target in predictors")
    work = d[num + cat + flags + [target]].copy()
    for key in flags + [target]:
        values = levels if key == target else BOOLEAN
        unexpected = set(work[key].dropna()) - set(values)
        if unexpected:
            raise ValueError(f"Unexpected {key} values: {unexpected}")
        work[key] = work[key].map({values[0]: 0, values[1]: 1})
    for key in num:
        work[key] = pd.to_numeric(work[key], errors="coerce")
    work = work.replace([np.inf, -np.inf], np.nan).dropna()
    cols = [work[num + flags]]
    for key in cat:
        values = sorted(work[key].unique())
        cols.append(
            pd.get_dummies(
                pd.Categorical(work[key], categories=values), prefix=key, dtype=float
            ).set_axis(work.index)
        )
    x = np.ascontiguousarray(pd.concat(cols, axis=1).to_numpy(), dtype="<f8")
    x = np.ascontiguousarray(x[:, np.ptp(x, axis=0) > 0])
    return work.index.to_numpy(), x, work[target].to_numpy(dtype=np.int64)


def _raw(row):
    d = pd.read_csv(_file(row), dtype=str, keep_default_na=False)
    for key in d.columns:
        d[key] = d[key].str.strip().replace({"": np.nan, "?": np.nan, "-": np.nan})
    return d


def _parse(d, i, name):
    if name == "penguins":
        d = d.rename(
            columns={
                "Individual ID": "animal",
                "Culmen Length (mm)": "length",
                "Culmen Depth (mm)": "depth",
                "Flipper Length (mm)": "flipper",
                "Body Mass (g)": "mass",
            }
        ).replace("NA", np.nan)
        d = _one(d, "studyName Species animal")
        data = _encode(
            d, "Sex", "length depth flipper mass", "Species", levels=("FEMALE", "MALE")
        )
    elif name == "portal":
        # NA is a valid species code. Asterisk in note2 flags data notes.
        d = d.assign(period=pd.to_numeric(d.period, errors="coerce"))
        d = d[(d.period > 0) & (d.pit_tag == "TRUE") & d.note2.isna() & d.id.notna()]
        d = d.sort_values("period", kind="stable").drop_duplicates("id").sort_index()
        data = _encode(d, "sex", "wgt hfl", "species month plot", levels=("F", "M"))
    elif name == "weather":
        d = _one(d, "RespondentID")
        d = d.rename(columns={key: f"q{j}" for j, key in enumerate(d.columns)})
        data = _encode(d, "q1", cat="q5 q6 q7 q8 q4", levels=("No", "Yes"))
    elif name == "squirrels":
        d = _one(_one(d, "unique_squirrel_id"), "hectare", i)
        data = _encode(
            d,
            "runs_from",
            "x y",
            "shift age primary_fur_color location",
            "running chasing climbing eating foraging tail_flags tail_twitches",
        )
    elif name == "nytrees":
        d = _one(_one(d, "tree_id"), "block_id", i)
        data = _encode(
            d,
            "sidewalk",
            "tree_dbh",
            "curb_loc health steward guards spc_latin boroname",
            levels=("NoDamage", "Damage"),
        )
    elif name == "cps":
        d = _one(_one(d, "school_id"), "address")
        data = _encode(
            d,
            "attendance_boundaries",
            "student_count_total student_count_low_income student_count_special_ed student_count_english_learners",
            levels=("N", "Y"),
        )
    elif name == "laarts":
        d = _one(_one(d, "cde_cds_code"), "cde_school_address")
        data = _encode(
            d,
            "charterschool",
            "schoolenrollment cde_englishlearnersschool cde_freereducedmealsschool",
            "cde_mingrade cde_maxgrade",
        )
    elif name == "brcrash":
        d = _one(_one(d, "incident_number"), "longitude latitude", i)
        dt = pd.to_datetime(d.crash_date, errors="coerce", format="ISO8601")
        d = d.assign(hour=dt.dt.hour, weekday=dt.dt.dayofweek, year=dt.dt.year).replace(
            "UNKNOWN", np.nan
        )
        data = _encode(
            d,
            "first_at_intersection",
            "hour year total_vehicles",
            "weekday first_road_surface weather lighting alignment",
        )
    elif name == "austree":
        d = _one(_one(_one(d, "permit_number"), "project_id", i), "property_id", i, 3)
        d = d.assign(
            year=pd.to_datetime(
                d.issued_date, errors="coerce", format="ISO8601"
            ).dt.year
        )
        # A permit may cover multiple trees. Accept only simple positive diameters.
        diameter = d.trunk_diameter.where(
            d.trunk_diameter.str.fullmatch(r"[0-9]+(?:\.[0-9]+)?", na=False)
        )
        d["trunk_diameter"] = diameter.where(
            pd.to_numeric(diameter, errors="coerce") > 0
        )
        data = _encode(
            d,
            "removal_of_regulated_tree",
            "year trunk_diameter",
            "council_district tree_condition",
            "public_tree",
        )
    elif name == "camperm":
        d = _one(_one(d, "id"), "full_address", i)
        data = _encode(
            d,
            "exterior_change",
            "building_cost electrical_cost plumbing_cost gas_cost hvac_cost",
        )
    elif name == "winnipeg":
        d = _one(_one(d, "inventory_component_id"), "signals_location_number", i)
        # Only the cardinal direction, never the street name.
        d["direction"] = d.accommodating_direction.str.upper().str.extract(
            r"(NORTHBOUND|EASTBOUND|SOUTHBOUND|WESTBOUND)$", expand=False
        )
        data = _encode(
            d,
            "reflective_tape",
            "section_count longitude latitude",
            "component_type_name direction alignment_type mount_type material_type head_colour",
        )
    elif name == "waev":
        d = _one(d, "dol_vehicle_id")
        data = _encode(
            d,
            "ev_type",
            "model_year",
            "zip_code legislative_district",
            levels=(
                "Plug-in Hybrid Electric Vehicle (PHEV)",
                "Battery Electric Vehicle (BEV)",
            ),
        )
    elif name == "ctess":
        d = _one(d, "project_name")
        data = _encode(
            d,
            "grid_edge",
            "total_system_power_kw total_system_energy_capacity total_system_quantity batteries_storage_cost",
            "county usda_rurality sector",
        )
    else:
        raise ValueError(name)
    return len(d), *data


def _separates(x, y):
    return len(np.unique(y)) < 2 or any(
        (x[y == v].max(0) < x[y != v].min(0)).any() for v in (0, 1)
    )


def _prepare(i, row):
    name = row["task"]
    d = _raw(row)
    stats = {
        "task": name,
        "raw": len(d),
        "eligible": "",
        "complete": "",
        "unique": "",
        "conflicts": "",
        "n": "",
        "p": "",
        "ones": "",
        "sensitive": "",
        "high": "",
        "status": "",
        "sha256": "",
    }
    if name in EXCLUDE:
        stats.update(status=EXCLUDE[name])
        return None, stats
    eligible, _, x, y = _parse(d, i, name)
    n, p = x.shape
    sep = _separates(x, y)
    order = np.random.default_rng([STREAM, i, 0]).permutation(n)
    x[x == 0] = 0
    buf = x.view(np.dtype((np.void, x.itemsize * p))).ravel()
    _, first, group, size = np.unique(
        buf[order], return_index=True, return_inverse=True, return_counts=True
    )
    positives = np.bincount(group.ravel(), weights=y[order])
    conflicts = int(((positives > 0) & (positives < size)).sum())
    keep = np.sort(order[first])
    if len(keep) > 3000:
        keep = np.sort(
            np.random.default_rng([STREAM, i, 1]).choice(keep, 3000, replace=False)
        )
    x, y = x[keep], y[keep]
    minority = np.bincount(y, minlength=2).min()
    failures = [
        reason
        for reason, flag in (
            ("separation", sep or _separates(x, y)),
            ("size", len(y) < 256),
            ("columns", not 2 <= p <= 600),
            ("compression", 5 * len(size) < n),
            ("minority", minority < 20 or 20 * minority < len(y)),
        )
        if flag
    ]
    stats.update(
        eligible=eligible,
        complete=n,
        unique=len(size),
        conflicts=conflicts,
        n=len(y),
        p=p,
        ones=int(y.sum()),
        sensitive=int(5 * len(size) < 4 * n),
        high=int(p > 64),
        status="+".join(failures) or "include",
        sha256=sha256(x.astype("<f8").tobytes() + y.astype("i1").tobytes()).hexdigest(),
    )
    return (name, x, y), stats


def _load(audit=False):
    sources = _csv(HERE / "panel_sources.csv")
    stats = _csv(HERE / "panel_stats.csv")
    if any(tuple(r["task"] for r in rows) != TASKS for rows in (sources, stats)):
        raise ValueError("Changed frame")
    seen = _prior()
    registry = read()
    for i, (src, expected) in enumerate(zip(sources, stats), 1):
        name = src["task"]
        keys = {
            src[k].casefold()
            for k in ("task", "source", "title", "card", "url", "sha256")
        }
        keys.update({src["card"].rsplit("/", 1)[-1].casefold(), expected["sha256"]})
        keys.discard("")
        if (seen & keys) or blocked_families(registry, *keys):
            raise ValueError(f"{name}: potential repeated source")
        seen.update(keys)
        if audit or expected["status"] == "include":
            triple, actual = _prepare(i, src)
            if expected != {k: str(v) for k, v in actual.items()}:
                raise ValueError(
                    f"{name}: transformed data differs from the frozen panel"
                )
            yield triple, actual


def panels():
    """Return all accepted (name, C-contiguous float64 X, int64 y) in frame order."""
    return [t for t, _ in _load()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit", action="store_true", help="Verify all sources including exclusions"
    )
    for _, row in _load(parser.parse_args().audit):
        print(row["task"], row["status"], row["n"], row["p"], row["ones"])
