"""Verify sampling, labels and fingerprints without fitting predictive models."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research.large102 import panel as p


def test_hash_before_parsing_and_explicit_predictors(tmp_path, monkeypatch):
    monkeypatch.setattr(p, "_CACHE", tmp_path)
    for source in p._SOURCES.values():
        path = tmp_path / Path(source.url).name
        path.write_bytes(b"not the frozen file")
        with pytest.raises(ValueError, match="SHA-256"):
            p._read(source)
        assert source.outcome not in (*source.numeric, *source.nominal)
        assert all(source.outcome not in key for key in source.keys)
    with pytest.raises(ValueError, match="Unknown"):
        p.load_split("unknown", 102011)
    epa = p._SOURCES["epa"]
    assert set(epa.raw) == {"year", "make", "model", "cylinders", "displ", "VClass", "drive",
                            "trany", "fuelType1", "atvType", "comb08"}
    assert set(p._SOURCES["jfk"].raw) == {"year", "month", "day", "origin", "carrier", "flight",
                                         "distance", "sched_dep_time", "sched_arr_time", "dep_delay"}


def test_complete_components_and_transitive_links():
    df = pd.DataFrame(dict(x=[3, 3, 4, 5, 6, 6], carrier=[1, 1, 1, 2, 2, 2],
                           flight=[1, 2, 2, 2, 1, 8], site=[7, 8, 9, 9, 10, 11]))
    ids = p._components(df, (("x",), ("carrier", "flight"), ("site",)))
    np.testing.assert_array_equal(ids[:, None] == ids[None, :],
                                  np.equal.outer(np.arange(6) < 4, np.arange(6) < 4))


def test_sample_does_not_depend_on_response():
    df = pd.DataFrame(dict(x=np.arange(128000), y=np.arange(128000) % 2))
    sample = p._sample(df)
    assert len(sample) == 120_000 and sample.index.is_unique
    assert p._sample(df.assign(y=1-df.y)).index.equals(sample.index)
    assert p._sample(df[:35000]).index.equals(df[:35000].index)
    for invalid in [df[:34999], pd.concat([df, df])]:
        with pytest.raises(ValueError, match="complete"):
            p._sample(invalid)


def test_heldout_nominal_and_label_changes():
    s = p._SOURCES["bayrent"]
    seq = np.arange(160)
    frame = pd.DataFrame(dict(year=2012, month=4, beds=2, sqft=seq+350, price=1999+seq % 2,
                              county="train"))
    x, y, tr, te, groups = p._split(frame, s, 102011)
    assert x.shape == (160, 5) and y.sum() == 80
    frame.loc[te, "county"] = "heldout"
    frame.loc[te, "price"] = 3999-frame.loc[te, "price"]
    z, labels, tr2, te2, groups2 = p._split(frame, s, 102011)
    np.testing.assert_array_equal(groups, groups2)
    np.testing.assert_array_equal(tr, tr2)
    np.testing.assert_array_equal(te, te2)
    np.testing.assert_array_equal(x[tr], z[tr])
    np.testing.assert_array_equal(y[tr], labels[tr])
    np.testing.assert_array_equal(1-y[te], labels[te])
    assert z.shape == x.shape and np.all(z[te, -1] == 0)


def test_exclude_conflicting_vehicles_and_use_schedule_only():
    f = pd.DataFrame(dict(year=[2004, 2008, 2012, 2015, 2019], make="M", model="N",
                          cylinders=4, displ=2., VClass="Small", drive="front", trany="Manual",
                          fuelType1="Regular Gasoline", atvType=[None, "EV", "Plug-in Hybrid",
                                                                "Hybrid", None], comb08=25))
    assert p._prepare("epa", f).index.tolist() == [3, 4]
    d = pd.DataFrame(dict(year=2013, day=[5, 6, 7, 8], month=2, origin=["LGA", "JFK", "JFK", "JFK"],
                          flight=1, carrier="AA", distance=700, sched_dep_time=905,
                          sched_arr_time=1259, dep_delay=[15, np.nan, 14, 15]))
    ready = p._prepare("jfk", d)
    assert ready.index.tolist() == [2, 3]
    assert (ready.departure_min == 545).all() and (ready.arrival_min == 779).all()
    with pytest.raises(ValueError, match="scheduled"):
        p._prepare("jfk", d.assign(sched_dep_time=960))


@pytest.mark.skipif(os.environ.get("BOOSTPATHS_102_AUDIT") != "1", reason="needs six public files")
def test_frozen_sources_and_split():
    from research.hybrid071.run import digest

    expected = {
        "diamonds": (53920, 40457, 13463, 26, 43533,
                     "f941fc9925a4643396793473db6487793c9e4ee307807d5664d9637e5332eca0"),
        "jfk": (109416, 81541, 27875, 32, 1074,
                "7dadb79ab468a3f2649ef79fc7c5bb9b9e850e26fb7ba8db697f45a7a90af3ae"),
        "epa": (39136, 29566, 9570, 51, 7071,
                "f52f8a2cc935c80e33fa8e2db303e92d1c67ce44a2e3ae8380eedff9679b1140"),
        "altfuel": (59430, 44653, 14777, 10, 42974,
                    "c503f0b89a8e03b9aea871b7f5fe84cdb963ee402cb89f9ad56b9dfcf56ff30a"),
        "bayrent": (52587, 38445, 14142, 24, 10940,
                    "ab769dd6abf7b104e6c72c513988491ed0c542f9e438e8cd4387205b1612c682"),
        "sftrees": (143348, 90075, 29925, 29, 60344,
                    "04e16907dbb34aa2112874d9ea8f59a128bc973b34b0351525b5b3e1dafc53dc"),
    }
    assert p.tasks() == list(expected)
    for name in p.tasks():
        source = p._SOURCES[name]
        complete = p._prepare(name, p._read(source))
        frame = p._sample(complete)
        x, y, tr, te, ids = p._split(frame, source, 102011)
        assert (len(complete), len(tr), len(te), x.shape[1], np.unique(ids).size,
                digest(x[tr], y[tr], x[te], y[te])) == expected[name]
        for key in source.keys:
            parts = pd.MultiIndex.from_frame(frame[list(key)])
            assert not parts[tr].isin(parts[te]).any()
        assert not np.isin(p._profile_keys(x[tr]), p._profile_keys(x[te])).any()
        assert set(y[tr]) == set(y[te]) == {0, 1}
        assert x.dtype == np.float64 and y.dtype == np.int8
        assert digest(*p.load_split(name, 102011)) == expected[name][-1]
