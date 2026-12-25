"""Independent arithmetic and offline integration checks for experiment 015."""
import hashlib
from itertools import product
import json
from pathlib import Path
import runpy
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
DESIGN = runpy.run_path(str(ROOT / "integration" / "support_audit_v1" / "design.py"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture(scope="module")
def files():
    metrics = ["world,algorithm,n_high,target,replicate,k,model,amount,history,leaves,bag,"
               "ordered,permuted,raw_amount,rarity,extra,path,joint,ratio,score"]
    worlds = ("null", "down", "up")
    algorithms = ("xgboost", "catboost", "lightgbm")
    for w, a, n, t, i in product(worlds, algorithms, (100, 9, 0), ("response", "error"), reversed(range(24))):
        # The primary subset has heterogeneous paired effects across engines,
        # repetitions and worlds. All other panels have quite different effects.
        model = 10
        amount = 11 + algorithms.index(a)
        if n == 9 and t == "error":
            history = 9 + (i % 4) + (a == "catboost") + {"null": 0, "down": -3, "up": 2}[w]
            ordered = 7 + (i == 0) - worlds.index(w)
        else:
            history, ordered = 40, 31
        metrics.append(f"{w},{a},{n},{t},{i},40,{model},{amount},{history},0,3,{ordered},6,4,0,x,2,3,7,9")
    data = ("\n".join(metrics)+"\n").encode()
    lock = json.dumps(dict(protocol_sha256="b"*64)).encode()
    manifest = dict(id="015", protocol_sha256="b"*64, protocol_lock_sha256=sha(lock),
                    files={"metrics.csv": sha(data), "other.csv": "a"*64})
    return {"metrics.csv": data, "manifest.json": json.dumps(manifest).encode(), "protocol.lock.json": lock}


def reference():
    # 72 counts per world and method. The history signal averages 10 + 5/6 in world null.
    return {
        "null": dict(history_model=60/2880, history_amount=-84/2880, ordered_permuted=75/2880),
        "down": dict(history_model=-156/2880, history_amount=-300/2880, ordered_permuted=3/2880),
        "up": dict(history_model=204/2880, history_amount=60/2880, ordered_permuted=-69/2880),
    }


def test_full_support_design_and_grouped_counts(files):
    assert DESIGN["validate_manifest"](files) == "b"*64
    rows = DESIGN["paired_rows"](files)
    assert len(rows) == 24 and DESIGN["CELLS"] == 1296
    assert DESIGN["nested"](DESIGN["contrasts"](rows)) == reference()
    rows[0]["hits"]["down"].pop("xgboost")
    with pytest.raises(ValueError, match="algorithm"):
        DESIGN["contrasts"](rows)


@pytest.mark.parametrize("name", ["metrics.csv", "protocol.lock.json"])
def test_inputs_are_pinned(files, name):
    with pytest.raises(ValueError, match="differs"):
        DESIGN["validate_manifest"]({**files, name: files[name]+b" "})


@pytest.mark.parametrize("old,new,problem", [
    (b"null,xgboost", b"up,xgboost", "duplicate"),
    (b"null,xgboost", b"clean,xgboost", "unplanned"),
    (b"null,xgboost", b"null,other", "unplanned"),
    (b"100,response", b"10,response", "unplanned"),
    (b"100,response", b"100,other", "unplanned"),
    (b"response,23", b"response,24", "unplanned"),
    (b"23,40,10", b"23,39,10", "unplanned"),
    (b"23,40,10", b"23,40,41", "exceeds"),
    (b"23,40,10", b"23,40,0.5", "integer"),
    (b"23,40,10", b"23,40,-1", "integer"),
    (b"4,0,x", b"4,nan,x", "integer"),
    (b"rarity,extra", b"rarity,rarity", "incorrect CSV header"),
    (b"rarity,extra", b"other,extra", "incorrect CSV header"),
    (b",x,2", b",x,x,2", "incorrect row width"),
    (b",x,2", b",x,41", "exceeds"),
])
def test_bad_row_outside_main_contrast(files, old, new, problem):
    assert old in files["metrics.csv"]
    with pytest.raises(ValueError, match=problem):
        DESIGN["paired_rows"]({**files, "metrics.csv": files["metrics.csv"].replace(old, new, 1)})


def test_missing_group_outside_primary(files):
    header, _, tail = files["metrics.csv"].split(b"\n", 2)
    with pytest.raises(ValueError, match="incomplete"):
        DESIGN["paired_rows"]({**files, "metrics.csv": header+b"\n"+tail})


@pytest.mark.skipif(not (ROOT.parent / "EpistemeOS/.git").exists(), reason="requires adjacent EpistemeOS")
def test_offline_episteme_015(tmp_path, files):
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    scores = str(tmp_path / "metrics.csv")
    cmd = [sys.executable, str(ROOT / "integration" / "audit_support.py"),
           "--work", str(tmp_path / "run")]
    receipt = json.loads(subprocess.check_output([*cmd, scores]))
    assert receipt["verify"] == "matched" and receipt["export_verified"]
    assert receipt["fixture_provider"] is True and receipt["outcome"] == "inconclusive"
    assert receipt["scientific_validity"] == "not_assessed"
    details = receipt["details"]
    assert details["primary"] == "up_history_model"
    assert (details["pairs"], details["metrics_rows"]) == (24, 1296)
    assert details["differences"] == reference()
    assert details["files"] == {k: sha(v) for k, v in files.items()}
    assert details["protocol_sha256"] == "b"*64
    assert json.loads(subprocess.check_output([*cmd, scores, "--verify"])) == receipt
    (tmp_path / "metrics.csv").write_bytes(files["metrics.csv"]+b"\n")
    check = subprocess.run([*cmd, scores, "--verify"], capture_output=True)
    assert check.returncode != 0 and b"metrics.csv differs from stored inputs" in check.stderr
