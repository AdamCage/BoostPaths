"""Numerical controls, completeness and EpistemeOS execution for the 005 pack."""
import hashlib
import itertools
import json
from pathlib import Path
import runpy
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
RANK = runpy.run_path(str(ROOT / "integration" / "transfer_audit_v1" / "ranking.py"))


@pytest.fixture(scope="module")
def data():
    rows = ["dataset,algorithm,n_train,replicate,row,instability,score,distance,shap,bag,order,"
            "leaves,base,support,full,permuted"]
    for dataset, method, size, rep in itertools.product(
            ("german", "banknote", "wine", "bank"), ("catboost", "xgboost", "lightgbm"),
            (300, 700), range(4)):
        for i in reversed(range(250)):
            # Truth and full pick 225..249. Base hits none, support hits half across
            # replicates, permuted hits a quarter. Tied scores must pick 0..24.
            rows.append(f"{dataset},{method},{size},{rep},{i},{i},1,1,1,1,1,1,0,"
                        f"{i if rep < 2 else 0},{i},{i if rep == 0 else 0}")
    return "\n".join(rows).encode()


def test_three_contrasts_and_ties(data):
    ranks = RANK["rankings"](data)
    assert len(ranks) == 96
    assert ranks[0]["top"]["base"] == list(range(25))
    assert RANK["contrasts"](ranks) == {
        "support_minus_base": .5, "full_minus_support": .5, "full_minus_permuted": .75}


def test_design_and_digest(data):
    with pytest.raises(ValueError, match="incomplete cohort"):
        RANK["rankings"](data.rsplit(b"\n", 1)[0])
    with pytest.raises(ValueError, match="unexpected or duplicate"):
        RANK["rankings"](data.replace(b"german,catboost,300,0,249,", b"german,catboost,300,0,248,", 1))
    with pytest.raises(ValueError, match="unexpected or duplicate"):
        RANK["rankings"](data.replace(b"german", b"unlisted", 1))
    with pytest.raises(ValueError, match="invalid numerical data"):
        RANK["rankings"](data.replace(b"249,249,", b"249,nan,", 1))
    manifest = json.dumps(dict(protocol_sha256="b"*64, scores_sha256="a"*64)).encode()
    with pytest.raises(ValueError, match="manifest"):
        RANK["validate_manifest"]({"scores.csv": data, "manifest.json": manifest})


@pytest.mark.skipif(not (ROOT.parent / "EpistemeOS/.git").exists(), reason="requires adjacent EpistemeOS")
def test_episteme_transfer_audit(tmp_path, data):
    scores = tmp_path / "scores.csv"
    scores.write_bytes(data)
    lock = json.dumps(dict(protocol_sha256="c"*64)).encode()
    (tmp_path / "protocol.lock.json").write_bytes(lock)
    manifest = dict(id="005", protocol_sha256="c"*64, protocol_lock_sha256=hashlib.sha256(lock).hexdigest(),
                    scores_sha256=hashlib.sha256(data).hexdigest())
    (tmp_path / "manifest.json").write_bytes(json.dumps(manifest).encode())
    cmd = [sys.executable, str(ROOT / "integration" / "audit_transfer.py"), "--work", str(tmp_path / "run")]
    receipt = json.loads(subprocess.check_output([*cmd, str(scores)]))
    assert receipt["verify"] == "matched" and receipt["export_verified"]
    assert receipt["details"]["rows"] == 24000 and receipt["details"]["cohorts"] == 96
    assert receipt["details"]["support_minus_base"] == 0.5
    assert receipt["details"]["full_minus_support"] == 0.5
    assert receipt["details"]["full_minus_permuted"] == 0.75
    assert receipt["fixture_provider"] is True
    assert receipt["scientific_validity"] == "not_assessed"
    assert json.loads(subprocess.check_output([*cmd, "--verify"])) == receipt
