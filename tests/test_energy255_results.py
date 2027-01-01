"""Published ensemble, paired ablations and offline HTML data."""
import json

import numpy as np
import pytest

from boostpaths.energy_paths.ensemble import EnergyBoostEnsemble
from research.energy255 import data, demo, ledger as l, tables
from research.guarded247 import audit


@pytest.mark.skipif(not data.META.exists(), reason="Run python -m research.energy255.data --fetch")
def test_public_api_on_actual_held_out_rows():
    t, j = "campaign", 0
    info = l.plan()["meta"][t][j]
    train, valid = [data.part(t, j, z, info) for z in range(2)]
    m = EnergyBoostEnsemble().fit(*train, eval_set=valid, groups=info["groups_x"])
    x, y = data.part(t, j, 2, info)
    expected = l.read(l.FITS)[t, j, "energy"]["results"]["mean"]
    score = audit.score(y, m.decision_function(x))
    for k in ("loss", "brier", "auc"):
        assert abs(score[k]-expected["score"][k]) < 1.e-12
    design = audit.match.design(t, train[0], x[:32], info["groups_x"])
    base, phi = m.explain(x[:32], reference=train[0][design.background])
    assert audit.match.compactness(phi)[0] == expected["display"]["size"]
    np.testing.assert_allclose(base+phi.sum(1), m.decision_function(x[:32]), atol=1.e-10)


def test_published_comparison_and_viewer():
    doc = l.plan()
    trials = l.read(l.TRIALS)
    decisions = l.decisions(doc, trials)
    assert l.LOCK.read_bytes() == l.encode(decisions)
    data_rows = list(tables.fold_rows(doc, trials, decisions, l.read(l.FITS)))
    assert len(data_rows) == 54*27
    grouped = tables.aggregate(data_rows, ("task", "method", "rule"), demo.METRICS)
    html = demo.render()
    actual = json.loads(html.split("const data=", 1)[1].split(";\n", 1)[0])
    for r in grouped:
        assert actual[r["task"]][r["method"]][r["rule"]] == {k: r[k] for k in demo.METRICS}
    assert html == (l.OUT/"Review.html").read_text(encoding="utf-8")
    assert "<script src=" not in html and "__PANEL__" not in html


def test_clock_or_curve_corruption_is_detected():
    doc = l.plan()
    row = json.loads(l.TRIALS.read_bytes().splitlines()[0])
    t, j, m = row["key"]
    grid = doc["grid"][t][j][m]
    l.validate(row, grid)
    row["clocks"][0][0] = -1
    with pytest.raises(ValueError, match="CPU"):
        l.validate(row, grid)
    row["clocks"][0][0] = 0
    row["paths"][0]["curve"][0] += .01
    with pytest.raises(ValueError, match="Trajectory"):
        l.validate(row, grid)
