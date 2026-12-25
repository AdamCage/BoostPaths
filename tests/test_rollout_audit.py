"""Independent arithmetic and offline integration checks for experiment 018."""
import hashlib
from itertools import product
import json
from pathlib import Path
import runpy
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
DESIGN = runpy.run_path(str(ROOT / "integration" / "rollout_audit_v1" / "design.py"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture(scope="module")
def files():
    metrics = ["world,algorithm,n_high,replicate,k,model,raw,scaled,context,leaves,bag,"
               "ordered,permuted,naive,ratio,score,step,amount,extra"]
    worlds = ("null", "repeat", "fade", "new")
    algorithms = ("xgboost", "catboost", "lightgbm")
    for w, a, n, i in product(worlds, algorithms, (0, 9), reversed(range(48))):
        # Excluded n=0 panels have a different signal. Reverse the replicate
        # order to distinguish pairing from extracting contiguous slices.
        if n == 9:
            raw = 11 + algorithms.index(a)
            scaled = 10 + worlds.index(w)
            context = 10 + i % 4
            permuted = 14 - (i == 0)
            ordered = 11 + 2 * worlds.index(w) + (a == "catboost")
        else:
            raw, scaled, context, permuted, ordered = 0, 40, 4, 3, 37
        metrics.append(f"{w},{a},{n},{i},40,10,{raw},{scaled},{context},0,3,"
                       f"{ordered},{permuted},1,2,3,7,9,x")
    data = ("\n".join(metrics)+"\n").encode()
    lock = json.dumps(dict(protocol_sha256="b"*64)).encode()
    manifest = dict(id="018", protocol_sha256="b"*64, protocol_lock_sha256=sha(lock),
                    files={"metrics.csv": sha(data), "other.csv": "a"*64})
    return {"metrics.csv": data, "manifest.json": json.dumps(manifest).encode(), "protocol.lock.json": lock}


def reference():
    # 144 count entries for each method and world. Check all 16 contrasts
    # directly from the totals implied by the fixture.
    return {
        "null": dict(ordered_context=-24/5760, ordered_permuted=-381/5760,
                     scaled_raw=-288/5760, ordered_scaled=192/5760),
        "repeat": dict(ordered_context=264/5760, ordered_permuted=-93/5760,
                       scaled_raw=-144/5760, ordered_scaled=336/5760),
        "fade": dict(ordered_context=552/5760, ordered_permuted=195/5760,
                     scaled_raw=0, ordered_scaled=480/5760),
        "new": dict(ordered_context=840/5760, ordered_permuted=483/5760,
                    scaled_raw=144/5760, ordered_scaled=624/5760),
    }


def test_full_rollout_design_and_grouped_counts(files):
    assert DESIGN["validate_manifest"](files) == "b"*64
    rows = DESIGN["paired_rows"](files)
    assert len(rows) == 48 and DESIGN["CELLS"] == 1152
    assert DESIGN["nested"](DESIGN["contrasts"](rows)) == reference()
    rows[0]["hits"]["fade"].pop("xgboost")
    with pytest.raises(ValueError, match="algorithm"):
        DESIGN["contrasts"](rows)


@pytest.mark.parametrize("name", ["metrics.csv", "protocol.lock.json"])
def test_inputs_are_pinned(files, name):
    with pytest.raises(ValueError, match="differs"):
        DESIGN["validate_manifest"]({**files, name: files[name]+b" "})


@pytest.mark.parametrize("old,new,problem", [
    (b"null,xgboost", b"repeat,xgboost", "duplicate"),
    (b"null,xgboost", b"clean,xgboost", "unplanned"),
    (b"null,xgboost", b"null,other", "unplanned"),
    (b",0,47,40", b",100,47,40", "unplanned"),
    (b",0,47,40", b",0,48,40", "unplanned"),
    (b"47,40,10", b"47,39,10", "unplanned"),
    (b"47,40,10", b"47,40,41", "exceeds"),
    (b"47,40,10", b"47,40,0.5", "integer"),
    (b"47,40,10", b"47,40,-1", "integer"),
    (b"7,9,x", b"7,nan,x", "integer"),
    (b"amount,extra", b"amount,amount", "incorrect CSV header"),
    (b"amount,extra", b"other,extra", "incorrect CSV header"),
    (b",9,x", b",9,x,x", "incorrect row width"),
    (b",9,x", b",41,x", "exceeds"),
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
def test_offline_episteme_018(tmp_path, files):
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    scores = str(tmp_path / "metrics.csv")
    cmd = [sys.executable, str(ROOT / "integration" / "audit_rollout.py"),
           "--work", str(tmp_path / "run")]
    receipt = json.loads(subprocess.check_output([*cmd, scores]))
    assert receipt["verify"] == "matched" and receipt["export_verified"]
    assert receipt["fixture_provider"] is True and receipt["outcome"] == "inconclusive"
    assert receipt["scientific_validity"] == "not_assessed"
    details = receipt["details"]
    assert details["primary"] == "repeat_ordered_context"
    assert (details["pairs"], details["metrics_rows"]) == (48, 1152)
    assert details["differences"] == reference()
    assert details["files"] == {k: sha(v) for k, v in files.items()}
    assert details["protocol_sha256"] == "b"*64
    assert json.loads(subprocess.check_output([*cmd, scores, "--verify"])) == receipt
    (tmp_path / "metrics.csv").write_bytes(files["metrics.csv"]+b"\n")
    check = subprocess.run([*cmd, scores, "--verify"], capture_output=True)
    assert check.returncode != 0 and b"metrics.csv differs from stored inputs" in check.stderr
