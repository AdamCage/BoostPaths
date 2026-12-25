"""Offline UCI 033 checks. Run python -m boostpaths.random_sources for the real CSV audit."""

import csv
import hashlib
import io

import numpy as np
import pytest

from boostpaths import holdout_data, random_sources as panel


def _csv(*rows):
    stream = io.StringIO()
    csv.writer(stream).writerows(rows)
    return stream.getvalue().encode("utf-8")


def test_panel_families_and_slices():
    ids = {s.uci_id for s in panel._SOURCES.values()}
    old = {s.uci_id for s in holdout_data._SOURCES.values()}
    assert len(panel.TASKS) == len(ids) == len({s.sha256 for s in panel._SOURCES.values()}) == 20
    assert ids.isdisjoint(old | {15, 16, 28, 143, 144, 186, 222, 267, 522})
    assert len(panel.NATIVE) == 14
    assert panel.DERIVED == ("cars", "cleveland", "ctg", "vertebral", "hcv", "dropout")
    assert set(panel.DERIVED).isdisjoint(panel.NATIVE)
    assert set(panel.NATIVE + panel.DERIVED) == set(panel.TASKS)
    assert len(panel.SYNTHETIC) == 6 and set(panel.SYNTHETIC) < set(panel.TASKS)
    for source in panel._SOURCES.values():
        assert set(source.positive).isdisjoint(source.negative)
        assert len(bytes.fromhex(source.sha256)) == 32
    with pytest.raises(ValueError, match="Unknown task"):
        panel.load_task("wdbc")


def test_verify_before_cache_and_on_read(monkeypatch, tmp_path):
    monkeypatch.setattr(panel, "_CACHE", tmp_path)
    raw = b"fixture"
    source = panel._SOURCES["adult"]._replace(sha256=hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(panel, "urlopen", lambda *a, **k: io.BytesIO(b"bad"))
    with pytest.raises(ValueError, match="SHA-256"):
        panel._download(source)
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(panel, "urlopen", lambda *a, **k: io.BytesIO(raw))
    assert panel._download(source) == raw
    monkeypatch.setattr(panel, "urlopen", lambda *a, **k: pytest.fail("unnecessary network call"))
    assert panel._download(source) == raw
    (tmp_path / "2.csv").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        panel._download(source)


@pytest.mark.parametrize("name,removed", [
    ("grid", ["stab"]),
    ("maintenance", ["UID", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]),
    ("nhanes", ["SEQN", "RIDAGEYR"]),
    ("glioma", ["Case_ID"]),
    ("auction", ["verification.time"]),
    ("ctg", ["CLASS"]),
    ("vertebral", ["degree_spondylolisthesis"]),
])
def test_exclude_secondary_targets_and_identifiers(name, removed):
    source = panel._SOURCES[name]
    labels = source.negative + source.positive
    raw = _csv(["x", *removed, source.target],
               *[[i, *([y] * len(removed)), y] for i, y in enumerate(labels)])
    X, y, _ = panel._encoded(name, raw)
    np.testing.assert_array_equal(X, np.arange(len(labels))[:, None])
    np.testing.assert_array_equal(y, [v in source.positive for v in labels])


def test_limited_columns_and_grouping_rules():
    blocked = {
        "bands": {"timestamp", "customer", "cylinder number", "job number", "band type"},
        "colic": {"hospital_number", "surgery", "lesion_site", "lesion_type", "lesion_subtype",
                  "outcome", "surgical_lesion", "cp_data"},
        "dropout": {"Debtor", "Tuition fees up to date", "Target"},
    }
    for task, forbidden in blocked.items():
        assert forbidden.isdisjoint(panel._KEEP[task])
    assert not any("sem" in k for k in panel._KEEP["dropout"])
    assert panel._GROUPS["bands"] == (("cylinder number",), ("job number",))
    assert len(panel._GROUPS["coupon"][0]) == 12


def test_chess_has_unnamed_final_class():
    header = [f"field{i}" for i in range(35)] + ["wtoeg"]
    raw = _csv(header, ["f"] * 35 + ["t", "nowin"], ["t"] * 35 + ["n", "won"])
    X, y, _ = panel._encoded("chess", raw)
    assert X.shape == (2, 36)
    np.testing.assert_array_equal(X[:, -1], [1, 0])
    np.testing.assert_array_equal(y, [0, 1])


def test_group_and_duplicate_collapse_without_access_to_labels():
    header = [*panel._KEEP["colic"], "hospital_number", "surgery", "surgical_lesion"]
    rows = [
        [1, 37, 88, 22, 38, 6, 250, 1, 1],
        [1, 39, 70, 24, 30, 7, 250, 2, 2],
        [9, 36, 45, 28, 24, 8, 251, 2, 2],
        [9, 36, 45, 28, 24, 8, 252, 1, 1],
        [9, 35, "NaN", 21, 33, 6, 253, 1, 1],
    ]
    X, y, counts = panel._prepare("colic", _csv(header, *rows))
    assert counts == (4, 3, 2) and X.shape == (2, 6)
    flipped = [[*r[:-1], 3-r[-1]] for r in rows]
    X2, y2, _ = panel._prepare("colic", _csv(header, *flipped))
    np.testing.assert_array_equal(X, X2)
    np.testing.assert_array_equal(y, 1 - y2)


def test_sampling_and_class_checks(monkeypatch):
    header = ["x", "class"]
    rows = [[i, "R" if i % 2 == 0 else "M"] for i in range(3031)]
    monkeypatch.setattr(panel, "_download", lambda s: _csv(header, *rows))
    X, y = panel.load_task("sonar")
    assert X.shape == (3000, 1) and X.dtype == np.float64 and y.dtype == np.int8
    order = np.random.Generator(np.random.PCG64(320151)).permutation(3031)[:3000]
    np.testing.assert_array_equal(X[:, 0], order)
    np.testing.assert_array_equal(y, order % 2)
    monkeypatch.setattr(panel, "_download", lambda s: _csv(header, *rows[:100]))
    with pytest.raises(ValueError, match="sample"):
        panel.load_task("sonar")
    monkeypatch.setattr(panel, "_download", lambda s: _csv(header, *[[i, "M"] for i in range(200)], [200, "R"]))
    with pytest.raises(ValueError, match="class count"):
        panel.load_task("sonar")
