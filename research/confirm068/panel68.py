"""Audit the entire frozen study panel before the initial benchmark."""

import argparse
import hashlib
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "explore067"))
PARTS = ("academic", "bench", "civic", "world", "reserve")
BLOCKS = {
    "education": "calcprof school76 profdisc phdpub wikihe oulad",
    "population": "wvsdegree beps97 slid94 usc90 laptop23",
    "online": "gvu97 so2019",
    "wildlife": "elephant nswild",
    "plants": "leafshape edfruit",
    "parks": "kakadu nyfield nygarden nyshore",
    "labour": "resumecall nyjobs",
    "restaurants": "compown pafood cosnap nydine",
    "justice": "rossi",
    "chemistry": "biodeg",
    "retail": "dresses",
    "media": "fbpaid",
    "service": "itsupport mdcable",
    "industry": "seismic",
    "weather": "ozone8 vtthunder",
    "water": "ctbore codam",
    "buildings": "camsun nycrane camroof calcheck edgarage nyhousing atxcredit",
    "care": "cocare pacare",
    "streets": "brlamp atxplate edwork wincycle winwalk",
    "municipal": "nyfare somtransit",
    "government": "ormeeting brorder calhome",
    "enforcement": "edhire edticket",
    "pets": "edpet",
    "polls": "friends15 filmfan comma",
    "games": "nflot",
}
CIVIC2 = [
    "somtransit",
    "brorder",
    "ormeeting",
    "camroof",
    "nyhousing",
    "atxcredit",
    "nygarden",
    "nyshore",
]
TEMPORAL = [
    "fbpaid",
    "itsupport",
    "seismic",
    "ozone8",
    "vtthunder",
    "nflot",
    "somtransit",
]
HUMAN = ["beps97", "slid94", "oulad", "usc90", "gvu97"]
CITIES = [
    "calhome",
    "calcheck",
    "edgarage",
    "edpet",
    "edhire",
    "edwork",
    "edfruit",
    "edticket",
    "wincycle",
    "winwalk",
    "nswild",
]


def prior():
    from budget68 import matrix_hash, old

    a = [
        {
            "task": k,
            "sha256": matrix_hash((0, 0, 0, 0, x, y)),
            "n": len(x),
            "p": x.shape[1],
        }
        for _, k, x, y in old.tables("pilot")
    ]
    b = pd.read_csv(
        HERE.parent / "explore067/transfer_curve.csv.gz",
        usecols=["task", "p", "data_hash", "test_count"],
    ).drop_duplicates("task")
    a.extend(
        {"task": z.task, "sha256": z.data_hash, "n": z.test_count + 128, "p": z.p}
        for z in b.itertuples()
    )
    pd.testing.assert_frame_equal(pd.DataFrame(a), pd.read_csv(HERE / "prior.csv"))


def audit(part, name, x, y, r):
    assert x.dtype == np.float64 and y.dtype == np.int64
    assert x.flags.c_contiguous and y.flags.c_contiguous
    n, p = x.shape
    assert 256 <= n <= 3000 and 2 <= p <= 600 and y.shape == (n,) and set(y) == {0, 1}
    assert min(y.sum(), n - y.sum()) >= max(20, 0.05 * n)
    assert np.isfinite(x).all() and np.unique(x, axis=0).shape == x.shape
    a, b = x[y == 0], x[y == 1]
    assert (a.max(0) >= b.min(0)).all() and (b.max(0) >= a.min(0)).all()
    sha = hashlib.sha256(
        x.astype("<f8").tobytes() + y.astype("i1").tobytes()
    ).hexdigest()
    assert (r.n, r.p, r.ones, r.sha256) == (n, p, y.sum(), sha), (part, name)
    assert 5 * r["unique"] >= r.complete >= r["unique"] >= n
    return {
        "panel": part,
        "task": name,
        "complete": r.complete,
        "unique": r["unique"],
        "conflicts": r.conflicts,
        "n": n,
        "p": p,
        "ones": y.sum(),
        "sensitive": int(5 * r["unique"] < 4 * r.complete),
        "high": int(p > 64),
        "status": "include",
        "sha256": sha,
    }


def assemble(parts):
    old = pd.read_csv(HERE / "prior.csv")
    assert old.task.nunique() == 119 == old.sha256.nunique()
    names = set(old.task)
    hashes = set(old.sha256)
    mapping = {k: f for f, group in BLOCKS.items() for k in group.split()}
    assert len(mapping) == sum(len(g.split()) for g in BLOCKS.values())
    rows, items = [], []
    for part in parts:
        mod = "source67" if part == "reserve" else part + "68"
        stats = (
            HERE.parent / "explore067/source_stats.csv"
            if part == "reserve"
            else HERE / (part + "_stats.csv")
        )
        panel = importlib.import_module(mod).panels()
        stats = pd.read_csv(stats).set_index("task")
        assert stats.index.is_unique
        assert {k for k, x, y in panel} == set(
            stats.index[stats.status == "include"]
        ), part
        for k, x, y in panel:
            r = audit(part, k, x, y, stats.loc[k])
            assert k not in names and r["sha256"] not in hashes, k
            names.add(k)
            hashes.add(r["sha256"])
            r["family"] = mapping[k]
            rows.append(r)
            items.append((part, k, x, y))
    return items, pd.DataFrame(rows)


def tables(init=False):
    items, frame = assemble(PARTS)
    for name, obj in [("panel_stats", frame), ("families", frame[["task", "family"]])]:
        path = HERE / (name + ".csv")
        if init:
            obj.to_csv(path, mode="x", index=False)
        pd.testing.assert_frame_equal(pd.read_csv(path), obj, check_dtype=False)
    return items


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--init", action="store_true")
    cli.add_argument("--prior", action="store_true")
    args = cli.parse_args()
    if args.prior:
        prior()
    items = tables(args.init)
    print(
        len(items),
        "tables",
        pd.read_csv(HERE / "families.csv").family.nunique(),
        "families",
    )
