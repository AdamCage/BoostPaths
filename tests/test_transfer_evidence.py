"""Consistency across the two numerical protocols and their post hoc analyses."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from boostpaths import ablation, transfer_report
from boostpaths.cli import sha

PUBLIC = Path("results/005")
CREDIT = Path("results/006")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_placebo_is_joint_permutation():
    leaf = np.arange(70).reshape(10, 7)
    key = "bank", "catboost", 300, 0, -1
    other = {**{"leaves": leaf}, "score": np.ones((10, 4))}
    one = ablation.extend(other, key)
    two = ablation.extend(other, key)
    for name in ablation.PLACEBOS:
        assert sorted(map(tuple, one[name])) == sorted(map(tuple, leaf))
        assert not np.array_equal(one[name], leaf)
        np.testing.assert_array_equal(one[name], two[name])
    assert len(set(m.tobytes() for k, m in one.items() if k in ablation.PLACEBOS)) == 5
    assert one["score"] is other["score"]


def test_linked_audit_and_replay():
    audit = load(PUBLIC / "episteme-receipt.json")
    assert audit["verify"] == "matched" and audit["export_verified"]
    assert audit["scientific_validity"] == "not_assessed"
    replay = load(Path("results/transfer-replay.json"))
    for folder in (PUBLIC, CREDIT):
        manifest = load(folder / "manifest.json")
        assert replay[folder.name]["files"] == manifest["files"]
        assert replay[folder.name]["protocol_sha256"] == manifest["protocol_sha256"]
    manifest = load(PUBLIC / "manifest.json")
    for field in ("scores_sha256", "protocol_sha256"):
        assert audit["details"][field] == manifest[field]
    for name, result in manifest["outcome"]["differences"].items():
        assert audit["details"][name] == result["mean"]


def test_illustration_matches_saved_rows():
    document = load(CREDIT / "hidden-drops.json")
    assert document["source"] == sha(CREDIT / "shift_rows.csv")
    assert document["code"] == sha(Path(transfer_report.__file__))
    with (CREDIT / "shift_rows.csv").open(newline="", encoding="utf-8") as file:
        summary, row = transfer_report.diagnostics(list(csv.DictReader(file)), [25, 30, 35, 40, 45, 50])
    assert summary == document["summary"]
    case = document["case"]
    assert (case["algorithm"], case["replicate"], case["row"]) == (
        row["algorithm"], int(row["replicate"]), int(row["row"]))
    for col in ("p", "q"):
        assert case[col] == pytest.approx([float(row[f"{col}{a}"]) for a in case["amounts"]])
    s = case["step"]
    q = np.array(case["q"])
    assert q[-1] > q[0] and q[s+1] < q[s]
    delta = np.diff(np.log(q / (1 - q)))[s]
    assert sum(c["difference"] for c in case["changes"]) == pytest.approx(delta)
    for c in case["changes"]:
        left, right = c["fork"]["values"]
        assert left <= c["fork"]["threshold"] < right
        assert c["difference"] == pytest.approx(c["increments"][1] - c["increments"][0])


def test_exploratory_predictions_have_no_misaligned_rows(tmp_path):
    task = ({"queries": 1}, ("bank", "catboost", 700, 1, -1))
    path = tmp_path / "fake.csv"
    path.write_text(",".join([*ablation.KEY, "row", *ablation.BLOCKS]) + "\n"
                    + "bank,catboost,700,1,-1,2," + ",".join(["0.5"]*9), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid ablation"):
        list(ablation._load_scores(path, [task]))
