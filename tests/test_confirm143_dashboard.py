"""Exercise dashboard data and all JS controls on synthetic tables only."""
import re
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

from research.confirm143 import dashboard as d, stats


def synthetic(quality=True, explanation=True):
    """Build paired scalar scores without reading any experimental results."""
    labels = {f"demo{i:02d}": f"Условное событие {i}" for i in range(34)}
    rows = []
    for i, task in enumerate(labels):
        for j, outer in enumerate(d.OUTERS):
            for k, model in enumerate(d.METHODS):
                own = k == 0
                offset = (i-16)*.0001+j*.0003
                delta = (-.004 if quality else .01)+offset
                harm = .002 if explanation else .052
                loss = .4+.002*i-.0001*k+(delta if own else 0)
                rows.append(dict(task=task, part="ab"[i//17], outer=outer, model=model,
                                 n_test=300+10*i+j, n_train=800+70*i+10*j, groups=10, features=17,
                                 n=32, categorical=3, eligible=True, max_error=1e-14,
                                 group_error=4e-15 if own else np.nan,
                                 logloss=loss, auc=.74+offset, brier=.22+offset,
                                 fraction90=.6+(offset+harm if own else 0),
                                 top3=.8+offset, mask_win=.68-offset, cpu=2+.1*k,
                                 prediction_us=11.+j, permutation_cpu=.42, steps=224,
                                 exact_cpu=.52 if own else np.nan))
    frame = pd.DataFrame(rows)
    panel = stats.aggregate(frame.drop(columns=["outer", "eligible"]), ["task", "part", "model"])
    panel["rank"] = panel.groupby("task").logloss.rank()
    pred, effects = stats.compare(panel)
    checks = pd.DataFrame({"error": [np.nan, 1.e-13]*204})
    verdict = stats.decision(34, pred, effects, frame, checks)
    strata = []
    for key, keep in (("a", panel.part == "a"), ("b", panel.part == "b"),
                      ("small", panel.n_train <= 2000), ("large", panel.n_train > 2000)):
        sub, subset = stats.compare(panel[keep])
        for record in sub.to_dict("records"):
            for row in subset[subset.rival == record["rival"]].itertuples():
                record[row.metric+"_delta"] = row.delta
                record[row.metric+"_upper"] = row.upper
            strata.append(dict(stratum=key, **record))
    return dict(splits=frame, tasks=panel, means=stats.aggregate(panel, ["model"]),
                predictive=pred, effects=effects, decision=pd.DataFrame([verdict]),
                strata=pd.DataFrame(strata), coalitions=checks), labels


@pytest.fixture(autouse=True)
def synthetic_only(monkeypatch):
    def forbidden():
        pytest.fail("The dashboard tests must not read the experimental archive")
    monkeypatch.setattr(d, "archive", forbidden)


@pytest.mark.parametrize("quality,explanation", [(True, True), (True, False), (False, True)])
def test_render_and_controls(quality, explanation):
    if not shutil.which("node"):
        pytest.skip("Node.js is required for JavaScript controls")
    tables, labels = synthetic(quality, explanation)
    page = d.render(tables, labels).decode()
    assert ('"joint":true' in page) == (quality and explanation)
    assert '"tasks":34' in page
    assert "@DATA@" not in page and '<script src=' not in page
    ids = re.findall(r' id="([a-zA-Z]+)"', d.HTML)
    assert len(set(ids)) == len(ids)
    assert set(re.findall(r"(?:show|\$)\('([A-Za-z]+)'", d.HTML)) <= set(ids)
    assert set(re.findall(r'href="#([a-zA-Z]+)"', d.HTML)) <= set(ids)


def test_wrong_decision_and_missing_rows():
    tables, labels = synthetic()
    tables["decision"].loc[0, "joint"] = False
    with pytest.raises(ValueError, match="joint decision"):
        d.payload(tables, labels)
    tables["splits"] = tables["splits"].iloc[1:]
    with pytest.raises(ValueError, match="Incomplete"):
        d.payload(tables, labels)
    tables["tasks"].loc[1, "model"] = d.OWN
    with pytest.raises(ValueError, match="Duplicate"):
        d.payload(tables, labels)


def test_changed_split_mean():
    tables, labels = synthetic()
    tables["splits"].loc[1, "logloss"] += .001
    with pytest.raises(ValueError, match="Inconsistent"):
        d.payload(tables, labels)


def test_cli_build_and_check(tmp_path, monkeypatch):
    path = tmp_path / "fake.html"
    monkeypatch.setattr(d, "DEST", path)
    monkeypatch.setattr(d, "archive", lambda: {})
    monkeypatch.setattr(d, "render", lambda tables: b"expected")
    monkeypatch.setattr(sys, "argv", ["dashboard", "--build"])
    d.main()
    monkeypatch.setattr(sys, "argv", ["dashboard", "--check"])
    d.main()
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="does not match"):
        d.main()
