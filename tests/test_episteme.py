"""Fixture checks for the post-hoc pack. No model fitting or external API calls."""
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "integration" / "boosting_trajectories_v1"
RECOMPUTE = runpy.run_path(str(PACK / "metrics.py"))["recompute"]
REPO = ROOT.parent / "EpistemeOS"


def fixture(rows=20):
    header = "world,n_train,replicate,row,instability,score,tail,bag,order,shuffle,leaves,combined,full,permuted"
    # First cohort: full hits all unstable rows, combined loses all. In the
    # second, full loses all to combined. The smaller cohort gets equal weight.
    lines = [header]
    for r, count in enumerate([rows, 10]):
        for i in reversed(range(count)):
            full = i if not r else -i
            lines.append(f"credit,300,{r},{i},{i},0,0,0,0,0,0,{-full},{full},0")
    data = "\n".join(lines).encode()
    manifest = dict(protocol_sha256="b"*64, scores_sha256=hashlib.sha256(data).hexdigest())
    return {"scores.csv": data, "manifest.json": json.dumps(manifest).encode()}


def test_macro_recall_order_control_and_row_ties():
    ranks, gain, control, _ = RECOMPUTE(fixture(29))
    assert ranks[0]["ids"]["permuted"] == [0, 1]
    assert ranks[0]["ids"]["full"] == [28, 27]
    assert gain == 0
    assert control == 0.5


def test_reject_changed_scores_and_invalid_data():
    data = fixture()
    data["scores.csv"] += b"\n"
    with pytest.raises(ValueError, match="scores_sha256 mismatch"):
        RECOMPUTE(data)
    for bad, match in [(b"credit,300,0,18,19", "duplicate"), (b"credit,300,0,19,nan", "invalid")]:
        data = fixture()
        data["scores.csv"] = data["scores.csv"].replace(b"credit,300,0,19,19", bad)
        data["manifest.json"] = json.dumps(dict(protocol_sha256="b"*64)).encode()
        with pytest.raises(ValueError, match=match):
            RECOMPUTE(data)


@pytest.mark.skipif(not (REPO / ".git").exists(), reason="requires adjacent EpistemeOS checkout")
def test_kernel_research_export_and_reverify(tmp_path):
    for name, data in fixture().items():
        (tmp_path / name).write_bytes(data)
    work = tmp_path / "run"
    cmd = [sys.executable, str(ROOT / "integration" / "run_episteme.py"), "--work", str(work)]
    first = subprocess.check_output([*cmd, str(tmp_path / "scores.csv")])
    receipt = json.loads(first)
    assert receipt["verify"] == "matched" and receipt["export_verified"]
    assert receipt["details"]["full_minus_combined"] == 0
    assert receipt["details"]["full_minus_permuted"] == 0.5
    assert receipt["outcome"] == "inconclusive"
    assert receipt["scientific_validity"] == "not_assessed"
    assert receipt["fixture_provider"] is True
    assert json.loads(subprocess.check_output([*cmd, "--verify"])) == receipt
    (work / "bundle" / "manuscript.md").write_bytes(b"modified")
    changed = subprocess.run([*cmd, "--verify"], capture_output=True)
    assert changed.returncode and b"invalid export member" in changed.stderr
