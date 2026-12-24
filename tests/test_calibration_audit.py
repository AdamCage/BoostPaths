"""Independent schema, pairing and offline integration checks for experiment 013."""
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
DESIGN = runpy.run_path(str(ROOT / "integration" / "calibration_audit_v1" / "design.py"))
NOISE = ("clean", "symmetric", "asymmetric", "localized")


def sha(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture(scope="module")
def files():
    metrics = ["dataset,replicate,mechanism,method,budget,calibrator,expected,ignored"]
    for dataset, i, noise, method in product(("credit", "linear", "interaction"),
                                              reversed(range(32)), NOISE, ("length", "standard")):
        for budget in (1000, 9, 25, 50, 100, 300, 0):
            for calibrator in (("offset", "platt") if budget else ("raw",)):
                # Heterogeneous paired differences, cancelling across worlds and repetitions.
                error = Decimal("0.4") + Decimal(i)/1000
                if method == "length":
                    delta = Decimal({"linear": -1, "interaction": 1, "credit": 0}[dataset])/100
                    delta += (Decimal(i)-Decimal("15.5"))/1000
                    delta += Decimal(NOISE.index(noise))/100 - Decimal(budget)/10000
                    error += delta + (Decimal(".001") if calibrator == "offset" else 0)
                metrics.append(f"{dataset},{i},{noise},{method},{budget},{calibrator},{error},other")
    data = "\n".join(metrics).encode()
    lock = json.dumps(dict(protocol_sha256="b"*64)).encode()
    manifest = dict(id="013", protocol_sha256="b"*64, protocol_lock_sha256=sha(lock),
                    files={"metrics.csv": sha(data), "tuning.csv": "a"*64})
    return {"metrics.csv": data, "manifest.json": json.dumps(manifest).encode(), "protocol.lock.json": lock}


def reference():
    return {noise: dict(raw_0=i/100, platt_50=(i*10-5)/1000,
                        platt_300=(i-3)/100, offset_50=(i*10-4)/1000)
            for i, noise in enumerate(NOISE)}


def test_complete_calibration_and_exact_pairing(files):
    assert DESIGN["validate_manifest"](files) == "b"*64
    pairs = DESIGN["paired_rows"](files)
    assert len(pairs) == 96
    assert DESIGN["nested"](DESIGN["contrasts"](pairs)) == reference()


@pytest.mark.parametrize("name", ["metrics.csv", "protocol.lock.json"])
def test_inputs_are_pinned(files, name):
    with pytest.raises(ValueError, match="differs"):
        DESIGN["validate_manifest"]({**files, name: files[name]+b" "})


@pytest.mark.parametrize("old,new,problem", [
    (b"31,clean,length,1000,offset", b"31,clean,length,1000,platt", "duplicate"),
    (b"31,clean,length,1000,offset", b"31,clean,length,1000,raw", "unplanned"),
    (b"31,clean,length,0,raw", b"31,clean,length,0,offset", "unplanned"),
    (b"credit,31,clean", b"credit,32,clean", "unplanned"),
    (b"credit,31,clean", b"credit,31,noisy", "unplanned"),
    (b"credit,31,clean", b"other,31,clean", "unplanned"),
    (b"31,clean,length", b"31,clean,adaptive", "unplanned"),
    (b",1000,offset,0.", b",1000,offset,-0.", "invalid expected"),
    (b",1000,offset,0.", b",1000,offset,nan", "invalid expected"),
    (b"expected,ignored", b"expected,expected", "incorrect CSV header"),
    (b",other", b",other,more", "incorrect row width"),
])
def test_bad_row(files, old, new, problem):
    assert old in files["metrics.csv"]
    with pytest.raises(ValueError, match=problem):
        DESIGN["paired_rows"]({**files, "metrics.csv": files["metrics.csv"].replace(old, new, 1)})


def test_missing_calibration_outside_reporting_subset(files):
    header, _, tail = files["metrics.csv"].split(b"\n", 2)
    with pytest.raises(ValueError, match="incomplete"):
        DESIGN["paired_rows"]({**files, "metrics.csv": header+b"\n"+tail})


@pytest.mark.skipif(not (ROOT.parent / "EpistemeOS/.git").exists(), reason="requires adjacent EpistemeOS")
def test_offline_episteme_013(tmp_path, files):
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    scores = str(tmp_path / "metrics.csv")
    cmd = [sys.executable, str(ROOT / "integration" / "audit_calibration.py"),
           "--work", str(tmp_path / "run")]
    receipt = json.loads(subprocess.check_output([*cmd, scores]))
    assert receipt["verify"] == "matched" and receipt["export_verified"]
    assert receipt["fixture_provider"] is True and receipt["outcome"] == "inconclusive"
    assert receipt["scientific_validity"] == "not_assessed"
    details = receipt["details"]
    assert details["primary"] == "localized_platt_50"
    assert (details["pairs"], details["metrics_rows"]) == (96, 9984)
    assert details["differences"] == reference()
    assert details["files"] == {k: sha(v) for k, v in files.items()}
    assert details["protocol_sha256"] == "b"*64
    assert json.loads(subprocess.check_output([*cmd, scores, "--verify"])) == receipt
    (tmp_path / "metrics.csv").write_bytes(files["metrics.csv"]+b"\n")
    check = subprocess.run([*cmd, scores, "--verify"], capture_output=True)
    assert check.returncode != 0 and b"metrics.csv differs from stored inputs" in check.stderr
