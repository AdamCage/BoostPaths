"""Offline checks for 028. Full panel byte audit runs via python -m boostpaths.holdout_data."""

import hashlib
import io

import numpy as np
import pytest

from boostpaths import holdout_data as hd


def test_independent_manifest():
    sources = list(hd._SOURCES.values())
    assert len(set(hd.TASKS)) == len({s.uci_id for s in sources}) == 22
    # German credit, wine, bank marketing, banknote, plus known aliases.
    assert not {28, 143, 144, 186, 222, 267, 522} & {s.uci_id for s in sources}
    assert len({bytes.fromhex(s.sha256) for s in sources}) == 22
    assert all(len(s.sha256) == 64 and s.positive != s.negative for s in sources)
    with pytest.raises(ValueError, match="Unknown"):
        hd.load_task("bank")


def test_only_verified_bytes_are_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(hd, "_CACHE", tmp_path)
    raw = b"fixture"
    source = hd._SOURCES["wdbc"]._replace(sha256=hashlib.sha256(raw).hexdigest())
    path = tmp_path / "17.csv"
    monkeypatch.setattr(hd, "urlopen", lambda url, timeout: io.BytesIO(b"wrong"))
    with pytest.raises(ValueError, match="SHA-256"):
        hd._download(source)
    assert not path.exists()
    monkeypatch.setattr(hd, "urlopen", lambda url, timeout: io.BytesIO(raw))
    assert hd._download(source) == path.read_bytes() == raw
    monkeypatch.setattr(hd, "urlopen", lambda url, timeout: pytest.fail("unexpected download"))
    assert hd._download(source) == raw
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        hd._download(source)


def test_deduplicate_after_id_and_missing_removal_ignore_labels():
    raw = b"ID,x,Diagnosis\n11,1,M\n12,1,B\n13,NaN,B\n14,2,B\n"
    x, y = hd._unique_rows("wdbc", raw)
    np.testing.assert_array_equal(x, [[1.0], [2.0]])
    np.testing.assert_array_equal(y, [1, 0])
    x2, y2 = hd._unique_rows("wdbc", raw.translate(bytes.maketrans(b"MB", b"BM")))
    np.testing.assert_array_equal(x, x2)
    np.testing.assert_array_equal(y, 1 - y2)


def test_fixed_levels_include_unobserved_and_unknown_votes():
    raw = b"Class,question\nrepublican,NaN\ndemocrat,n\n"
    x, y = hd._unique_rows("votes", raw)
    np.testing.assert_array_equal(x, [[0, 0, 1], [1, 0, 0]])
    np.testing.assert_array_equal(y, [1, 0])
    with pytest.raises(ValueError, match="Unknown code"):
        hd._unique_rows("votes", raw.replace(b"NaN", b"other"))


def test_remove_followup_time_and_keep_both_exudates():
    x, y = hd._unique_rows("failure", b"time,age,death_event\n55,62,1\n30,43,0\n")
    np.testing.assert_array_equal(x, [[62], [43]])
    np.testing.assert_array_equal(y, [1, 0])
    raw = (b"Class,pre_screening,exudate3,exudate3,am_fm_classification\n"
           b"1,1,7,8,1\n0,0,9,10,0\n")
    x, y = hd._unique_rows("retinopathy", raw)
    np.testing.assert_array_equal(x, [[7, 8], [9, 10]])
    np.testing.assert_array_equal(y, [1, 0])


def test_row_cap_is_reproducible_without_target(monkeypatch):
    def fixture(invert):
        return ("ID,x,Diagnosis\n" + "".join(
            f"{i},{i},{'BM'[(i + invert) % 2]}\n" for i in range(3100)
        )).encode("ascii")

    monkeypatch.setattr(hd, "_download", lambda source: fixture(0))
    x, y = hd.load_task("wdbc")
    assert x.shape == (3000, 1) and y.shape == (3000,)
    assert x.dtype == np.float64 and y.dtype == np.int8
    order = np.random.Generator(np.random.PCG64(280017)).permutation(3100)
    np.testing.assert_array_equal(x[:, 0], order[:3000])
    monkeypatch.setattr(hd, "_download", lambda source: fixture(1))
    x2, y2 = hd.load_task("wdbc")
    np.testing.assert_array_equal(x2, x)
    np.testing.assert_array_equal(y2, 1 - y)
