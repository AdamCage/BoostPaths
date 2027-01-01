"""Synthetic fixtures only. No live download, repository label or prediction access."""
from email.message import Message
import io

import numpy as np
import pandas as pd
import pytest

from research.consolidation import external_options as e
from research.consolidation.adapters import split_valid


def fake(key, n=1200):
    _, _, fields, integers, floats = e.SCHEMA[key]
    i = np.arange(n)
    df = pd.DataFrame({col: i.copy() if col in integers.split()+floats.split() else ["group"]*n
                       for col in fields.split()})
    cells = [f"{50+j/10000}, {2+j/10000}" for j in i]
    if key == "vanpave":
        df["object_id"] = i
        df["street_name"] = i//6
        df["pci_rating"] = np.where(i%2, "Very Poor", "Very Good")
        df["geo_point_2d"] = cells
    elif key == "melbtree":
        df["latitude"] = 50+i/10000
        df["longitude"] = 2+i/10000
        df["com_id"] = i
        df["diameter_breast_height"] = np.where(i%2, 30, 29)
    elif key == "frdnb":
        df["numero_d_etablissement"] = [f"0{j}" for j in i]
        df["code_departement"] = i%60
        df["session"] = "2018"
        df["admis"] = 40
        df["presents"] = 100
        df = pd.concat([df, df.assign(session="2019", admis=np.where(i%2, 90, 89))])
    elif key == "bselpower":
        df["time"] = pd.date_range("2018-01-01", periods=n).strftime("%Y-%m-%d")
        df["stromverbrauch"] = 100+i%2
    elif key == "plnwater":
        df["date"] = pd.date_range("2019-01-01", periods=n, freq="12h", tz="UTC").astype(str)
        df["turbidite_ntu"] = 5+i%2
    elif key == "brurack":
        df["geo_point_2d"] = cells
        df["capacity"] = 7+i%2
    else:
        df["siren"] = [f"0{j}" for j in i]
        if key == "frdg21":
            df["ndept"] = i%60
            df["cft"] = 100
        else:
            df["pft"] = 400
            df["cft"] = 400+i%2
    return df


def write(folder, key, df):
    path = folder / f"{key}.csv"
    df.to_csv(path, sep=";", encoding="utf-8-sig", index=False)
    return e._digest(path)


def synthetic(folder, task):
    hashes = {k: write(folder, k, fake(k)) for k in e.sources(task)}
    return e.roles(task, folder, hashes)


def test_stage_without_network(tmp_path, monkeypatch):
    calls = []

    def fixture(url, timeout):
        calls.append(url)
        body = io.BytesIO(fake("brurack").to_csv(sep=";", index=False).encode())
        body.status = 200
        body.headers = Message()
        body.headers["Content-Type"] = "text/csv; charset=utf-8"
        return body

    monkeypatch.setattr(e, "urlopen", fixture)
    hashes = e.stage("brurack", tmp_path)
    assert e.stage("brurack", tmp_path) == hashes
    assert len(calls) == 1
    assert len(e.roles("brurack", tmp_path, hashes)) == 3
    with pytest.raises(ValueError, match="manifest"):
        e.roles("brurack", tmp_path, {})
    with pytest.raises(ValueError, match="changed"):
        e.roles("brurack", tmp_path, {"brurack":"0"*64})
    with pytest.raises(ValueError, match="Unregistered"):
        e.stage("unknown", tmp_path)


@pytest.mark.parametrize("task, width, ncat", [
    ("vanpave", 7, 4), ("melbtree", 7, 5), ("brurack", 6, 4),
    ("bselpower", 4, 0), ("plnwater", 7, 0), ("frdnb", 10, 3), ("frdg", 194, 5),
])
def test_synthetic_schema_and_coverage(tmp_path, task, width, ncat):
    folds = synthetic(tmp_path, task)
    assert len(folds) == (1 if task in ("bselpower", "plnwater") else 3)
    for r in folds:
        assert r["task"] == task and len(r["cats"]) == ncat
        assert r["x"].shape == (len(r["y"]), width)
        assert not any(c.endswith("_next") for c in r["fields"])
        assert set(r["fields"]).isdisjoint({
            "station", "date", "time", "siren", "ident", "ndept", "numero_d_etablissement",
            "code_departement", "street_name", "com_id", "object_id", "gid", "capacity",
            "pci_rating", "stromverbrauch", "diameter_breast_height", "turbidite_ntu"})
        assert abs(r["y"].mean()-.5) < .001
        train, valid, test = r["parts"]
        v = {"time":r["time"][valid]} if "time" in r else {"g":r["group"][valid]}
        stop, cal = split_valid(v, 266011+r["fold"])
        units = [set(r["group"][p]) for p in (train, valid[stop], valid[cal], test)]
        assert len(set.union(*units)) == sum(map(len, units))
        if "time" in r:
            assert all(max(a)+4 <= min(b) for a,b in zip(units, units[1:]))
        if task == "frdnb":
            assert np.all(r["x"][:, r["fields"].index("admis")] == 40)
        if task == "frdg":
            assert np.all(r["x"][:, r["fields"].index("cft")] == 100)
    if len(folds) == 3:
        heldout = np.concatenate([r["parts"][2] for r in folds])
        np.testing.assert_array_equal(np.sort(heldout), np.arange(len(folds[0]["y"])))


@pytest.mark.parametrize("problem", ["repeat", "class", "unknown", "bad_column", "integer", "coordinate", "low"])
def test_input_rejection(tmp_path, problem):
    df = fake("vanpave")
    if problem == "repeat":
        df.loc[0,"object_id"] = df.loc[1,"object_id"]
    elif problem == "class":
        df["pci_rating"] = "Very Poor"
    elif problem == "unknown":
        df.loc[0,"pci_rating"] = "unknown"
    elif problem == "bad_column":
        df["leak"] = df["pci_rating"]
    elif problem == "integer":
        df["length_m"] = .1
    elif problem == "coordinate":
        df.loc[0,"geo_point_2d"] = "92, 0"
    else:
        df = df.iloc[:200]
    hashes = {"vanpave":write(tmp_path, "vanpave", df)}
    with pytest.raises(ValueError):
        e.roles("vanpave", tmp_path, hashes)


def test_no_filter_on_test_class_and_inner_checks(tmp_path):
    r, = synthetic(tmp_path, "bselpower")
    profiles = e._encode(pd.DataFrame(r["x"]), [])[1]
    train, valid, test = r["parts"]
    r["y"][test] = 0
    e._check(r, profiles)
    modified = profiles.copy()
    modified[test[0]] = modified[train[0]]
    with pytest.raises(ValueError):
        e._check(r, modified)
    r["y"][valid] = 1
    with pytest.raises(ValueError, match="validation half"):
        e._check(r, profiles)
    r["group"] = r["group"].copy()
    r["group"][valid] = 0
    with pytest.raises(ValueError, match="validation blocks"):
        e._check(r, profiles)


def test_transitive_exact_collisions_and_cross_time_purge():
    ids = e._components(["a","a","b","b","c","d"], [0,1,1,2,2,3])
    assert len(set(ids)) == 2 and ids[0] == ids[4]
    days = np.arange(600)
    profiles = days.copy()
    profiles[599] = profiles[1]
    train, valid, test = e._windows(days, profiles)
    assert 1 not in train and 599 in test and len(valid)%2 == 0
