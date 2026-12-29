"""Panel 068. Municipal, survey and sports records. No fitting."""

import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from worldraw68 import HERE, RAW, SOURCE, download

KEY = {
    "calhome": "globalid getbusid",
    "calcheck": "processid x_coord+y_coord",
    "edgarage": "account_number latitude+longitude",
    "edpet": "row_id pet_id",
    "edhire": "row_id",
    "edwork": "file_number",
    "edfruit": "id",
    "edticket": "row_id",
    "wincycle": "id",
    "winwalk": "address_id block_id",
    "nswild": "harvest_id report_card_id",
}
NUM = {
    "calcheck": "x_coord y_coord",
    "edgarage": "year_built lot_size latitude longitude",
    "edhire": "latitude longitude",
    "edwork": "latitude longitude",
    "edfruit": "diameter_breast_height condition_percent latitude longitude",
    "wincycle": "length",
    "nswild": "harvest_year",
}
CAT = {
    "calhome": "comdistcd",
    "calcheck": "inspectiontype disciplinetype jobtypedescription",
    "edgarage": "ward",
    "edpet": "animal_type sex neighbourhood_id",
    "edhire": "vehicle_for_hire_type",
    "edwork": "work_reason",
    "edfruit": "location_type",
    "edticket": "bylaw_code bylaw_section",
    "wincycle": "road_location",
    "winwalk": "street_type street_side priority plow_zone has_alley",
    "nswild": "harvest_method county",
}
DATE = {
    "calhome": "first_iss_dt",
    "calcheck": "issuedate",
    "edpet": "transaction_date",
    "edhire": "inspection_date",
    "edwork": "start_date",
    "edfruit": "planted_date",
    "edticket": "issue_date",
    "nswild": "date_of_kill",
}


def canada(name):
    f = pd.DataFrame(json.loads((RAW / name).read_bytes()))
    raw = len(f)
    earliest = {
        "calcheck": "inspectioncompleteddate",
        "edpet": "transaction_date",
        "calhome": "first_iss_dt",
    }
    if name in earliest:
        f = f.sort_values(earliest[name], kind="stable")
    for group in KEY[name].split():
        cols = group.split("+")
        f = f.dropna(subset=cols).drop_duplicates(cols)
    if name == "calhome":
        f = f.sort_index()
    y = f[SOURCE[name][-1]].map(
        {True: 1, False: 0, "Y": 1, "N": 0, "Yes": 1, "No": 0, "M": 1, "F": 0}
    )
    x = f[NUM.get(name, "").split()].apply(pd.to_numeric)
    if name in DATE:
        t = pd.to_datetime(f[DATE[name]], format="mixed", errors="coerce")
        x["year"] = t.dt.year
        if name != "edfruit":
            x["month"] = t.dt.month
            x["day"] = t.dt.day
            x["weekday"] = t.dt.day_of_week
        if name == "edticket":
            x["hour"] = t.dt.hour
    if name in ("winwalk", "wincycle"):

        def coords(v):
            if not isinstance(v, dict):
                return []
            p = v["coordinates"]
            return p if name == "winwalk" else p[0][0][:2] + p[-1][-1][:2]

        x = x.join(pd.DataFrame([coords(v) for v in f.location], index=f.index))
    cats = (
        f[CAT[name].split()]
        .astype("string")
        .replace(["", "Unknown", "X", "Unspecified"], pd.NA)
    )
    return raw, x, cats, y


def survey(name):
    f = pd.read_csv(
        RAW / name, encoding="cp1252", skiprows=[1] if name == "filmfan" else []
    )
    raw = len(f)
    assert f.RespondentID.is_unique and f.RespondentID.notna().all()
    if name != "comma":
        f = f[f.iloc[:, 1] == "Yes"]
    use = {
        "friends15": [2, 4, 6, 8, 10, 52, 60, 61, 62, 63, 64],
        "filmfan": list(range(32, 38)),
        "comma": list(range(4, 13)),
    }
    cats = f.iloc[:, use[name]].replace(
        ["I don't know", "Prefer not to answer", "Not sure"], pd.NA
    )
    y = f.iloc[:, int(SOURCE[name][-1])].map({"Yes": 1, "No": 0})
    return raw, pd.DataFrame(index=f.index), cats, y


def games():
    f = pd.read_csv(RAW / "nflot", low_memory=False)
    raw = len(f)
    f = f[f.season.between(2017, 2024) & f.game_type.eq("REG") & f.overtime.notna()]
    assert f.game_id.is_unique and f.game_id.notna().all()
    x = f[["season", "week", "home_rest", "away_rest"]].copy()
    clock = pd.to_datetime(f.gametime, format="%H:%M")
    x["time"] = clock.dt.hour * 60 + clock.dt.minute
    return (
        raw,
        x,
        f[["weekday", "roof", "surface", "home_team", "away_team"]],
        f.overtime,
    )


def perfect(x, y):
    if np.unique(y).size < 2:
        return True
    a, b = x[y == 0], x[y == 1]
    return bool(((a.max(0) < b.min(0)) | (b.max(0) < a.min(0))).any())


def build(name):
    raw, nums, cats, label = (
        canada(name) if name in KEY else games() if name == "nflot" else survey(name)
    )
    mask = label.notna() & nums.notna().all(axis=1) & cats.notna().all(axis=1)
    y = label[mask].to_numpy(dtype=np.int64)
    x = np.column_stack(
        (
            nums[mask].to_numpy(dtype=float),
            pd.get_dummies(cats[mask], dtype=float).to_numpy(),
        )
    )
    assert np.isfinite(x).all() and set(y) <= {0, 1}
    full = len(y)
    separated = perfect(x, y)
    seed = int.from_bytes(name.encode(), "little")
    choices = {}
    conflicts = set()
    for i in np.random.default_rng([680310, seed, 0]).permutation(full):
        key = x[i].tobytes()
        if y[choices.setdefault(key, i)] != y[i]:
            conflicts.add(key)
    keep = sorted(choices.values())
    if len(keep) > 3000:
        keep = np.sort(
            np.random.default_rng([680310, seed, 1]).choice(keep, 3000, replace=False)
        )
    y = y[keep]
    x = x[keep]
    if len(x):
        x = np.ascontiguousarray(x[:, np.ptp(x, axis=0) > 0])
    n, p = x.shape
    reasons = [
        reason
        for cond, reason in (
            (n < 256, "size"),
            (not 2 <= p <= 600, "width"),
            (len(choices) < 0.2 * full, "profiles"),
            (min(y.sum(), n - y.sum()) < max(20, 0.05 * n), "balance"),
            (separated or perfect(x, y), "separation"),
        )
        if cond
    ]
    digest = hashlib.sha256(
        x.astype("<f8").tobytes() + y.astype("i1").tobytes()
    ).hexdigest()
    stats = {
        "task": name,
        "raw": raw,
        "eligible": label.count(),
        "complete": full,
        "unique": len(choices),
        "conflicts": len(conflicts),
        "n": n,
        "p": p,
        "ones": y.sum(),
        "sensitive": int(len(choices) < 0.8 * full),
        "high": int(p > 64),
        "status": "+".join(reasons) or "include",
        "sha256": digest,
    }
    return stats, (name, x, y)


def panels(init=False):
    catalog = pd.read_csv(HERE / "world_sources.csv").set_index("task")
    assert list(catalog.index) == list(SOURCE)
    stats, tables = [], []
    for name in SOURCE:
        assert download(name) == catalog.loc[name, "sha256"], name
        row, table = build(name)
        stats.append(row)
        if row["status"] == "include":
            tables.append(table)
    summary = pd.DataFrame(stats)
    dest = HERE / "world_stats.csv"
    if init:
        summary.to_csv(dest, index=False, mode="x")
    pd.testing.assert_frame_equal(pd.read_csv(dest), summary, check_dtype=False)
    return tables


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--init", action="store_true")
    panels(cli.parse_args().init)
    print(pd.read_csv(HERE / "world_stats.csv").iloc[:, :-1].to_string(index=False))
