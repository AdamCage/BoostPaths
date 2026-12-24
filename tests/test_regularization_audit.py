"""Budget, exact pairing and integration checks for the 011 EpistemeOS pack."""
from decimal import Decimal
import hashlib
from itertools import product
import json
from pathlib import Path
import runpy
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
DESIGN = runpy.run_path(str(ROOT / "integration" / "regularization_audit_v1" / "design.py"))
EXPECTED = dict(log_loss=-.003, expected_loss=.002, ece=0., instability=.016, response_mae=-.01)


def sha(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture(scope="module")
def files():
    metrics = ["replicate,n_high,method,trial,log_loss,expected_loss,ece,instability,response_mae,extra"]
    tuning = ["replicate,n_high,method,trial,val_loss"]
    names = ("length", "direction", "curvature", "adaptive", "shrink", "business", "xgb", "dart", "standard")
    for rep, n, method in product(reversed(range(16)), [9, 0, 100], names):
        key = f"{rep},{n},{method}"
        # Even repetitions contain a tie at the minimum. The smaller index wins.
        for trial in reversed(range(6)):
            lower = trial == 4 or (trial == 2 and rep % 2 == 0)
            tuning.append(f"{key},{trial}," + ("0.10" if lower else "0.11"))
        trial_id = 4 if rep % 2 else 2
        if n == 9 and method == "standard":
            vals = "0.7,0.6,0.1,0.9,0.03"
        elif n == 9 and method == "adaptive":
            instability = Decimal("0.901") + Decimal(rep) / 500
            vals = f"0.697,0.602,0.10,{instability},0.02"
        else:
            vals = "0.1,0.1,0.1,0.1,0.1"
        metrics.append(f"{key},{trial_id},{vals},ignored")
    tables = {"metrics.csv": "\n".join(metrics).encode(), "tuning.csv": "\n".join(tuning).encode()}
    lock = json.dumps(dict(protocol_sha256="b"*64)).encode()
    manifest = dict(id="011", protocol_sha256="b"*64, protocol_lock_sha256=sha(lock),
                    files={k: sha(v) for k, v in tables.items()})
    return {**tables, "manifest.json": json.dumps(manifest).encode(), "protocol.lock.json": lock}


def test_complete_tuning_and_exact_pairing(files):
    assert DESIGN["validate_manifest"](files) == "b"*64
    pairs = DESIGN["paired_rows"](files)
    assert [r["replicate"] for r in pairs] == list(range(16))
    assert DESIGN["contrasts"](pairs) == EXPECTED


@pytest.mark.parametrize("name", ["metrics.csv", "tuning.csv", "protocol.lock.json"])
def test_inputs_are_pinned(files, name):
    with pytest.raises(ValueError, match="differs"):
        DESIGN["validate_manifest"]({**files, name: files[name] + b" "})


@pytest.mark.parametrize("name,old,new,problem", [
    ("metrics.csv", b"14,9,adaptive,2,", b"14,9,adaptive,4,", "trial differs"),
    ("metrics.csv", b"15,9,adaptive,4,", b"15,9,adaptive,2,", "trial differs"),
    ("metrics.csv", b"15,0,dart", b"15,0,standard", "duplicate selected"),
    ("metrics.csv", b"0.697", b"nan", "invalid numeric"),
    ("metrics.csv", b"0.697", b"-0.1", "out of range"),
    ("tuning.csv", b"15,0,dart,5,", b"15,0,dart,4,", "duplicate trial"),
    ("tuning.csv", b"15,0,dart,5,", b"15,0,dart,6,", "unplanned group"),
    ("tuning.csv", b"15,0,dart,4,0.10", b"15,0,dart,4,0.13", "trial differs"),
])
def test_bad_row(files, name, old, new, problem):
    assert old in files[name]
    with pytest.raises(ValueError, match=problem):
        DESIGN["paired_rows"]({**files, name: files[name].replace(old, new, 1)})


@pytest.mark.parametrize("name", ["metrics.csv", "tuning.csv"])
def test_missing_row(files, name):
    with pytest.raises(ValueError, match="incomplete"):
        DESIGN["paired_rows"]({**files, name: files[name].rsplit(b"\n", 1)[0]})


@pytest.mark.skipif(not (ROOT.parent / "EpistemeOS/.git").exists(), reason="requires adjacent EpistemeOS")
def test_offline_episteme_011(tmp_path, files):
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    scores = str(tmp_path / "metrics.csv")
    cmd = [sys.executable, str(ROOT / "integration" / "audit_regularization.py"),
           "--work", str(tmp_path / "run")]
    receipt = json.loads(subprocess.check_output([*cmd, scores]))
    assert receipt["verify"] == "matched" and receipt["export_verified"]
    assert receipt["fixture_provider"] is True and receipt["outcome"] == "inconclusive"
    assert receipt["scientific_validity"] == "not_assessed"
    details = receipt["details"]
    assert (details["pairs"], details["n_high"], details["trials_per_method"]) == (16, 9, 6)
    assert (details["metrics_rows"], details["tuning_rows"]) == (432, 2592)
    assert details["adaptive_minus_standard"] == EXPECTED
    assert details["files"] == {k: sha(v) for k, v in files.items()}
    assert details["protocol_sha256"] == "b"*64
    assert json.loads(subprocess.check_output([*cmd, scores, "--verify"])) == receipt
    (tmp_path / "tuning.csv").write_bytes(files["tuning.csv"] + b"\n")
    check = subprocess.run([*cmd, scores, "--verify"], capture_output=True)
    assert check.returncode != 0 and b"tuning.csv differs from stored inputs" in check.stderr
