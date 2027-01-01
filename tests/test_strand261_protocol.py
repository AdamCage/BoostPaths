"""Audit published selection decisions without using observations."""
from copy import deepcopy
from functools import lru_cache

import pytest

from research.strand261 import ledger as l
from research.strand261 import checks, tables


@lru_cache(maxsize=1)
def _load():
    return checks.fits()


def test_selection_and_assignment_coverage():
    doc, old, fits = _load()
    assert len(fits) == 69
    assert len(old) == 276
    assert sum(info["n"][-1] for v in doc["meta"].values() for info in v) == 331189
    parts, cal, costs = tables.diagnostics(fits)
    assert (len(parts), len(cal), len(costs)) == (207, 552, 69)
    for row in parts:
        assert row["active"] == sum(row[k] for k in ("main", "joint", "frequency"))
        assert row["active"] == sum(row["order_"+str(k)] for k in (1, 2, 3))
    sections = tables.panel(doc)
    for a, b in (("focus", "remaining"), ("arena", "carte"), ("high", "other"), ("small", "wide")):
        assert set(sections[a]).isdisjoint(sections[b])
        assert set(sections[a]+sections[b]) == set(sections["all"])


@pytest.mark.parametrize("target", ("roles", "stop", "compile", "bad_sign", "policy",
                                    "diagonal", "counts", "merged", "lower"))
def test_audit_rejects_changed_validation_record(target):
    doc, old, rows = _load()
    fit = deepcopy(rows["amazon", 0]["fit"])
    prev = old["amazon", 0, "crest"]["fit"]
    first = fit["halves"][0]
    if target == "roles":
        fit["fold"] = "0"*64
    elif target == "stop":
        first["paths"][0]["kept"] += 1
    elif target == "compile":
        first["fits"]["tree"]["shift"] += .001
    elif target == "bad_sign":
        first["fits"]["strand"]["weights"][0] = -.01
    elif target == "policy":
        first["fits"]["tree"]["blocks"][2] = .25
    elif target == "diagonal":
        fit["dictionary"]["fits"]["diagonal"]["theta"][0] += .1
    elif target == "counts":
        fit["dictionary"]["fits"]["strand"]["logistic"]["cells"] += 1
    elif target == "merged":
        fit["outputs"]["diagonal"]["merge"] = 1.e-6
    elif target == "lower":
        first["fits"]["single"]["gap"] = -1.e-6
    with pytest.raises(ValueError):
        checks.inspect_fit(fit, doc["meta"]["amazon"][0], prev)
