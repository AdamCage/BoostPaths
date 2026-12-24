"""Independent comparisons using saved scalar rows, without training imports."""
from collections import defaultdict
import csv
from decimal import Decimal
import json
from pathlib import Path

import pytest

from boostpaths.cli import sha


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


@pytest.mark.parametrize("id_,groups,trials", [("010", 1024, 6144), ("011", 432, 2592), ("012", 576, 3456)])
def test_budget_and_selected_trial(id_, groups, trials):
    root = Path("results") / id_
    selected, probes = rows(root/"metrics.csv"), rows(root/"tuning.csv")
    assert len(selected) == groups and len(probes) == trials
    def key(r):
        return r.get("dataset"), r["replicate"], r.get("noise", r.get("n_high")), r["method"]
    by_key = defaultdict(list)
    for probe in probes:
        by_key[key(probe)].append((Decimal(probe["val_loss"]), int(probe["trial"])))
    assert len(by_key) == len(set(map(key, selected))) == groups
    for row in selected:
        choices = by_key[key(row)]
        assert sorted(i for _, i in choices) == list(range(6))
        assert min(choices)[1] == int(row["trial"])


def test_current_receipt_and_source_records():
    folder = Path("results/011")
    receipt = read(folder/"episteme-receipt.json")
    assert receipt["verify"] == "matched" and receipt["export_verified"]
    assert receipt["scientific_validity"] == "not_assessed"
    for name, value in receipt["details"]["files"].items():
        assert value == sha(folder/name)
    m = read(folder/"manifest.json")
    assert receipt["details"]["protocol_sha256"] == m["protocol_sha256"]
    differences = receipt["details"]["adaptive_minus_standard"]
    assert set(differences) == {"expected_loss", "log_loss", "ece", "instability", "response_mae"}
    for field, difference in differences.items():
        assert difference == pytest.approx(m["outcome"]["differences"][field]["mean"], abs=1e-14)
    replay = read(Path("results/regularization-replay.json"))
    for name, summary in replay.items():
        doc = read(Path("results")/name/"manifest.json")
        assert summary["matched_outcome"] and doc["protocol_sha256"] == summary["protocol_sha256"]
        assert summary["files"] == doc["files"]


def test_repeated_levels_never_pooled_in_012():
    folder = Path("results/012")
    summaries = read(folder/"manifest.json")["outcome"]["comparisons"]
    for rate, summary in summaries.items():
        values = [r for r in rows(folder/"metrics.csv") if float(r["noise"]) == float(rate)]
        for field in ("expected", "calibrated"):
            gain = sum(Decimal(r[field])*(1 if r["method"] == "length" else -1)
                       for r in values)/72
            assert len(values) == 144
            assert summary[field]["mean"] == pytest.approx(float(gain), abs=1e-14)
