import csv
import json

import numpy as np
import pytest
from scipy.special import expit

from boostpaths.check_credit import verify_credit


def _write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def audit(tmp_path):
    """Two repeats with zero and perfect gain. No models are trained."""
    config = dict(n_high=[0, 9], replicates=2, queries=10, amounts=list(range(25, 51, 5)),
                  seed=123, bootstrap_resamples=500, min_gain=.05, model={"iterations": 10})
    base = dict(active=0, mass=0., top_share=0., cancellation=0.,
                reverse=0, flat=1, reverse_any=0, flat_any=1)
    for amount in config["amounts"]:
        base[f"p{amount}"] = expit(amount / 50 - .8)
        base[f"q{amount}"] = .3
        base[f"mae{amount}"] = abs(base[f"p{amount}"] - .3)
    base.update(p_high=base["p30"], q_high=.3, mae_high=base["mae30"],
                mae_gap=base["p50"] - base["p25"])
    rows, pairs, summary = [], [], []
    for level in config["n_high"]:
        for rep in range(2):
            ids = dict(n_high=level, replicate=rep)
            for i in reversed(range(10)):
                # All targets tie. The profile ranks row 1 ahead by only one ULP.
                profile = np.nextafter(.25, 1.) if i == 1 else .25
                rows.append(dict(**ids, row=i, amount=30, revenue=95, **base, score_gap=.25,
                                 score_profile=profile, score_contrast=.25 if rep else profile,
                                 score_ordered=.25, score_permuted=profile))
            pairs.append(dict(**ids, **base, recall_gap=1, recall_profile=0,
                              recall_contrast=rep, recall_ordered=1, recall_permuted=0,
                              gain=rep, order_gain=1-rep, shuffle_gain=1))
        summary.append(dict(n_high=level, **base, recall_gap=1, recall_profile=0,
                            recall_contrast=.5, recall_ordered=1, recall_permuted=0,
                            gain=.5, order_gain=.5, shuffle_gain=1, gain_low=0, gain_high=1))
    for name, records in [("rows", rows), ("replicates", pairs), ("summary", summary)]:
        _write(tmp_path / f"credit_{name}.csv", records)
    outcome = dict(rows=40, pairs=4, gain=.5, gain_low=0., gain_high=1., verdict="inconclusive")
    (tmp_path / "manifest.json").write_text(json.dumps({"outcome": outcome}), encoding="utf-8")
    return config, outcome


def test_credit_audit_recomputes_order_ties_and_interval(tmp_path, audit):
    config, outcome = audit
    assert verify_credit(config, tmp_path) == outcome


@pytest.mark.parametrize("file,field", [
    ("rows", "row"), ("rows", "amount"), ("rows", "flat_any"), ("rows", "mae_gap"),
    ("replicates", "n_high"), ("replicates", "recall_profile"),
    ("summary", "gain"), ("summary", "gain_low"),
])
def test_credit_audit_detects_changed_values(tmp_path, audit, file, field):
    path = tmp_path / f"credit_{file}.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        data = list(csv.DictReader(stream))
    data[0][field] = float(data[0][field]) + 1
    _write(path, data)
    with pytest.raises(ValueError):
        verify_credit(audit[0], tmp_path)


def test_credit_audit_rejects_missing_rows(tmp_path, audit):
    path = tmp_path / "credit_rows.csv"
    path.write_text("\n".join(path.read_text().splitlines()[:-1]), encoding="utf-8")
    with pytest.raises(ValueError, match="credit_rows.csv"):
        verify_credit(audit[0], tmp_path)


@pytest.mark.parametrize("key,value", [("gain_high", .99), ("verdict", "promising"), ("pairs", 3)])
def test_credit_audit_rejects_wrong_outcome(tmp_path, audit, key, value):
    config, outcome = audit
    outcome[key] = value
    (tmp_path / "manifest.json").write_text(json.dumps({"outcome": outcome}), encoding="utf-8")
    with pytest.raises(ValueError, match=key):
        verify_credit(config, tmp_path)
