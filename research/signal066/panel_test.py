"""Verify keys, source outcomes, matrix integrity and sampling without fitting."""

import csv
from hashlib import sha256

import numpy as np
import pandas as pd
import panel66 as panel

# Independent mapping to raw fields. Secondary keys must also be unique.
FIELDS = {
    "penguins": (
        ["studyName|Species|Individual ID"],
        "Sex",
        "MALE",
        "Culmen Length (mm)|Culmen Depth (mm)|Flipper Length (mm)|Body Mass (g)",
    ),
    "portal": (["id"], "sex", "M", "wgt|hfl"),
    "weather": (
        ["RespondentID"],
        "Do you typically check a daily weather report?",
        "Yes",
        "",
    ),
    "squirrels": (["unique_squirrel_id", "hectare"], "runs_from", "true", "x|y"),
    "nytrees": (["tree_id", "block_id"], "sidewalk", "Damage", "tree_dbh"),
    "cps": (
        ["school_id", "address"],
        "attendance_boundaries",
        "Y",
        "student_count_total|student_count_low_income|student_count_special_ed|student_count_english_learners",
    ),
    "laarts": (
        ["cde_cds_code", "cde_school_address"],
        "charterschool",
        "true",
        "schoolenrollment|cde_englishlearnersschool|cde_freereducedmealsschool",
    ),
    "brcrash": (
        ["incident_number", "longitude|latitude"],
        "first_at_intersection",
        "true",
        "",
    ),
    "austree": (
        ["permit_number", "project_id", "property_id"],
        "removal_of_regulated_tree",
        "true",
        "",
    ),
    "camperm": (
        ["id", "full_address"],
        "exterior_change",
        "true",
        "building_cost|electrical_cost|plumbing_cost|gas_cost|hvac_cost",
    ),
    "winnipeg": (
        ["inventory_component_id", "signals_location_number"],
        "reflective_tape",
        "true",
        "section_count|longitude|latitude",
    ),
    "waev": (
        ["dol_vehicle_id"],
        "ev_type",
        "Battery Electric Vehicle (BEV)",
        "model_year",
    ),
    "ctess": (
        ["project_name"],
        "grid_edge",
        "true",
        "total_system_power_kw|total_system_energy_capacity|total_system_quantity|batteries_storage_cost",
    ),
}


def _validate_selected(name, source, idx, x, y):
    row = source.iloc[idx]
    ids, target, positive, numeric = FIELDS[name]
    for key in ids:
        cols = key.split("|")
        assert not row.duplicated(cols).any()
        assert not row[cols].isin(["", "-", "?"]).any().any()
    assert row[target].nunique() == 2
    assert np.array_equal(row[target].eq(positive).to_numpy(), y)
    if numeric:
        raw = row[numeric.split("|")].to_numpy(dtype=float)
        np.testing.assert_allclose(x[:, : raw.shape[1]], raw, rtol=1e-14)
    if name == "portal":
        assert row.pit_tag.eq("TRUE").all() and row.note2.eq("").all()
        assert row.period.astype(float).min() > 0
        ok = source.loc[
            source.pit_tag.eq("TRUE")
            & source.note2.eq("")
            & source.period.astype(float).gt(0)
        ]
        minima = ok.period.astype(float).groupby(ok.id).min()
        assert np.array_equal(minima.loc[row.id], row.period.astype(float))
    if name == "weather":
        assert np.all(x.sum(axis=1) == 5)
        past = panel.ROOT / "outputs" / "auto064" / "third" / "flying.csv"
        if past.exists():
            earlier = pd.read_csv(past, usecols=["respondent_id"], dtype=str)
            assert not (set(earlier.respondent_id) & set(source.RespondentID))
    if name == "brcrash":
        expected = np.column_stack(
            [row.crash_date.str[11:13], row.crash_date.str[:4], row.total_vehicles]
        ).astype(float)
        assert np.array_equal(expected, x[:, :3])
        assert (x[:, 3:].sum(1) == 5).all()
    if name == "austree":
        expected = np.column_stack(
            [row.issued_date.str[:4], row.trunk_diameter]
        ).astype(float)
        np.testing.assert_allclose(expected, x[:, :2])
        assert np.array_equal(x[:, 2], row.public_tree.eq("true"))
    if name == "winnipeg":
        assert (x[:, 3:].sum(1) == 6).all()
    if name == "waev":
        assert (x[:, 1:].sum(1) == 2).all()


def _rebuild(i, source, report):
    name = source["task"]
    rawfile = panel.CACHE / (name + ".csv")
    assert sha256(rawfile.read_bytes()).hexdigest() == source["sha256"]
    raw = pd.read_csv(rawfile, dtype=str, na_filter=False)
    assert len(raw) == int(report["raw"])
    if name not in FIELDS:
        assert report["status"] == panel.EXCLUDE[name]
        assert report["sha256"] == ""
        if name == "fulton":
            assert set(raw["type"]) == {"COS", "R", ""}
        else:
            assert raw.routes_ser.str.len().max() > 20
        return None
    eligible, idx, x, y = panel._parse(panel._raw(source), i, name)
    assert len(idx) == len(x) == len(y) == int(report["complete"])
    assert eligible == int(report["eligible"])
    _validate_selected(name, raw, idx, x, y)
    assert np.isfinite(x).all() and set(y) == {0, 1}
    for label in (0, 1):
        assert not (x[y == label].max(0) < x[y != label].min(0)).any()
    groups = {}
    conflicts = set()
    # Keyed dictionary and Python equality, independent of byte ordering and NumPy unique.
    for j in np.random.default_rng([660117, i, 0]).permutation(len(y)):
        key = tuple(x[j])
        first = groups.setdefault(key, j)
        if y[first] != y[j]:
            conflicts.add(key)
    assert len(groups) == int(report["unique"])
    assert len(conflicts) == int(report["conflicts"])
    assert 5 * len(groups) >= len(x)
    assert bool(int(report["sensitive"])) == (5 * len(groups) < 4 * len(x))
    keep = sorted(groups.values())
    if len(keep) > 3000:
        keep = sorted(
            np.random.default_rng([660117, i, 1]).choice(keep, 3000, replace=False)
        )
    a, b = x[keep], y[keep]
    n, p = a.shape
    assert (n, p, b.sum()) == (int(report["n"]), int(report["p"]), int(report["ones"]))
    assert 256 <= n <= 3000 and 2 <= p <= 600
    assert np.bincount(b).min() >= max(20, 0.05 * n)
    assert len(set(map(tuple, a))) == len(a)
    assert (
        sha256(a.astype("<f8").tobytes() + b.astype("i1").tobytes()).hexdigest()
        == report["sha256"]
    )
    for label in (0, 1):
        assert not (a[b == label].max(0) < a[b != label].min(0)).any()
    return a, b


def verify():
    with (panel.HERE / "panel_sources.csv").open(encoding="utf-8") as src:
        sources = list(csv.DictReader(src))
    audit = list(panel._load(audit=True))
    public = panel.panels()
    assert [name for name, _, _ in public] == list(FIELDS)
    assert len(sources) == len(audit) == 15
    matrices = {name: (x, y) for name, x, y in public}
    assert len({r["sha256"] for r in sources}) == len(sources)
    for i, (src, (_, stats)) in enumerate(zip(sources, audit), 1):
        assert src["task"] == stats["task"]
        rebuilt = _rebuild(i, src, stats)
        if rebuilt is None:
            continue
        x, y = matrices[src["task"]]
        assert x.flags.c_contiguous and x.dtype == np.float64 and y.dtype == np.int64
        assert np.array_equal(x, rebuilt[0]) and np.array_equal(y, rebuilt[1])
    print(
        "verified",
        len(sources),
        "sources,",
        len(public),
        "tasks,",
        sum(len(x) for _, x, y in public),
        "profiles",
    )


if __name__ == "__main__":
    verify()
