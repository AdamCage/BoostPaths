from pathlib import Path

import numpy as np
import pytest

from boostpaths import cohorts


@pytest.mark.parametrize("name,n,d,positives", [
    ("german", 1000, 50, 300),
    ("banknote", 1348, 4, 610),
    ("wine", 1359, 11, 719),
    ("bank", 4521, 47, 521),
])
def test_frozen_cohorts(name, n, d, positives):
    X, y = cohorts.load(name)
    assert X.shape == (n, d) and y.shape == (n,)
    assert np.isfinite(X).all() and set(y) == {0, 1}
    assert len(np.unique(X, axis=0)) == n
    assert y.sum() == positives
    if name == "wine":
        source = np.loadtxt("data/public/transfer/winequality-red.csv", delimiter=";", skiprows=1)
        rows = np.sort(np.unique(source[:, :-1], axis=0, return_index=True)[1])
        np.testing.assert_array_equal(X, source[rows, :-1])
        np.testing.assert_array_equal(y, source[rows, -1] >= 6)


def test_bank_features_exclude_call_duration_and_response():
    raw = Path("data/public/transfer/bank.csv").read_bytes()
    header, first = raw.splitlines()[:2]
    changed = first.split(b";")
    changed[11] = b"99999"
    changed[-1] = b'"yes"' if changed[-1] == b'"no"' else b'"no"'
    X, y = cohorts._bank(b"\n".join([header, first, b";".join(changed)]))
    np.testing.assert_array_equal(X[0], X[1])
    assert y[0] != y[1]
    assert X[0, 9:].sum() == 6


def test_unknown_and_modified_data_fail_closed(monkeypatch):
    with pytest.raises(ValueError, match="Unknown dataset"):
        cohorts.load("new")
    monkeypatch.setattr(Path, "read_bytes", lambda path: b"bad")
    with pytest.raises(ValueError, match="SHA-256"):
        cohorts.load("bank")
