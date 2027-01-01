"""Verify the synthetic smoke ledger off-line, including deliberate corruptions of copies."""
import json
from pathlib import Path
import shutil

import pytest

from research.consolidation import verify_stats as verify, score, engine, data


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(engine.canonical(value)+b"\n")


@pytest.fixture
def public_copy(tmp_path, monkeypatch):
    folder = tmp_path/"published"
    folder.mkdir()
    for name in ("smoke.json","smoke.freeze.json","smoke.locks.jsonl","smoke.predictions.json"):
        shutil.copy(score.OUT/name,folder/name)
    shutil.copytree(score.OUT/"smoke",folder/"smoke")
    def forbidden(*args, **kwargs):
        pytest.fail("No reading local cache, labels, or prediction arrays during ledger verification")
    monkeypatch.setattr(score, "OUT", folder)
    monkeypatch.setattr(score, "load_truth", forbidden)
    monkeypatch.setattr(score, "check_cache", forbidden)
    monkeypatch.setattr(data, "read", forbidden)
    monkeypatch.setattr(engine, "read", forbidden)
    monkeypatch.setattr(engine, "check_cache", forbidden)
    monkeypatch.setattr(engine.np, "load", forbidden)
    return folder


def test_read_only_offline(public_copy):
    def files():
        return {p:data.sha(p) for p in public_copy.rglob("*") if p.is_file()}
    before = files()
    got = verify.verify("smoke")
    assert got["jobs"] == 6 and got["rows"] > got["attempts"] > 6 and got["pairs"] > 0
    assert files() == before
    with pytest.raises(ValueError):
        verify.verify("../D")


@pytest.mark.parametrize("panel", ["S","H"])
def test_deployed_winner_has_to_be_affordable(panel):
    job=dict(panel=panel,public=True,method="weave262",profiles=[[256,50,0],[768,50,0]],B=12)
    a=[dict(k=i,profile=p,status="ok",validation=.5-.1*i,validation_hash="a"*64,cpu=8.,
            cumulative=8.*(1+i),wall=9.*(1+i),models=6) for i,p in enumerate(job["profiles"])]
    d=dict(chosen=[0],cpu=16.,wall=18.,status="ok",usable_cpu=8.,models=6)
    r=dict(outputs={"budget":dict(sha256="b"*64,status="ok")})
    lock=dict(attempts=a,decisions={"budget":d})
    verify._attempts(job,lock,r)
    d["chosen"]=[1]
    with pytest.raises(ValueError,match="decision"):
        verify._attempts(job,lock,r)


@pytest.mark.parametrize("attack", ["role", "job_key", "task", "status", "sha256", "fold", "lost_attempt",
                                    "loss", "ranking", "pairs", "wrong_choice", "cpu", "coverage", "scorer"])
def test_corrupt_ledgers(public_copy, attack):
    ledger = public_copy/"smoke/folds.csv"
    if attack in ("status", "sha256", "task", "fold", "loss", "cpu"):
        rows = score.read_csv(ledger)
        if attack == "fold":
            rows.pop()
        else:
            rows[0][attack] = dict(status="inference_failure",task="moved",loss="0.75",cpu="12",
                                   sha256="0"*64)[attack]
        ledger.write_bytes(score.csv_blob(rows))
    elif attack in ("ranking", "pairs", "coverage"):
        path = ledger.with_name(attack+".csv")
        rows = score.read_csv(path)
        rows.pop()
        path.write_bytes(score.csv_blob(rows))
    elif attack in ("lost_attempt", "wrong_choice"):
        path = public_copy/"smoke.locks.jsonl"
        locks = score.read_lines(path)
        if attack == "lost_attempt":
            # Never the winning one. A losing attempt is mandatory too.
            lock = next(l for l in locks if len(l["attempts"]) > 1)
            picked = lock["decisions"]["budget"]["chosen"]
            k = next(i for i in range(len(lock["attempts"])) if i not in picked)
            lock["attempts"].pop(k)
        else:
            # Even a recomputed lock digest cannot legitimate a false selection.
            locks[0]["decisions"]["budget"]["chosen"] = []
            receipts = engine.read_json(public_copy/"smoke.predictions.json")
            import hashlib
            receipts[0]["lock"] = hashlib.sha256(engine.canonical(locks[0])+b"\n").hexdigest()
            write_json(public_copy/"smoke.predictions.json",receipts)
        path.write_bytes(b"".join(engine.canonical(r)+b"\n" for r in locks))
    elif attack == "job_key":
        path = public_copy/"smoke.freeze.json"
        frozen = engine.read_json(path)
        frozen["jobs"][0]["key"] = "0"*64
        write_json(path, frozen)
    elif attack == "role":
        path = public_copy/"smoke.json"
        roles = engine.read_json(path)
        roles[0]["files"]["query"] = "0"*64
        write_json(path, roles)
    else:
        path = public_copy/"smoke/scoring.json"
        write_json(path, dict(engine.read_json(path),scorer="0"*64))
    with pytest.raises(ValueError):
        verify.verify("smoke")


def test_offline_diagnostic_projection(public_copy):
    # This is a new synthetic file tree under tmp_path, unrelated to the real D panel.
    name = "maxbias_control"
    r = dict(engine.read_json(public_copy/"smoke.json")[0], panel="D")
    write_json(public_copy/"D.json",[r])
    ledger = public_copy/(name+"_predictions.jsonl")
    items = [dict(task="fixture", fold=0, family="fixture", method=k, status="ok", cpu=1.,
                  wall=2., sha256="1"*64, filename=k+".npy") for k in ("left","right")]
    ledger.write_bytes(b"".join(engine.canonical(x)+b"\n" for x in items))
    write_json(public_copy/(name+"_manifest.json"),dict(rows=2,ledger=data.sha(ledger)))
    directory = public_copy/name
    metadata = verify._extra(name,{("fixture",0):r})
    write_json(directory/"scoring.json",dict(panel="D",diagnostic=name,rows=2,inputs=engine.fingerprint(metadata),
        rules=data.sha(verify.HERE/"decision_rule.yaml"),scorer=data.sha(Path(score.__file__)),
        statistics=data.sha(Path(verify.stats.__file__))))
    rows = [dict(item,origin="new",panel="D",family="fixture",p=7,temporal=False,categorical=True,
                 grouped=True,n=24,brier=.3,auc=.6,ap=.6,loss=.7,ece=.1,tail=.5) for item in metadata]
    (directory/"folds.csv").write_bytes(score.csv_blob(rows))
    verify.stats.summarize(rows,"D",directory)
    assert verify.verify(name)["rows"] == 2
    ledger.write_bytes(ledger.read_bytes() + b"\n")
    with pytest.raises(ValueError,match="diagnostic ledger"):
        verify.verify(name)


def test_decision_keys(public_copy):
    s,h = public_copy/"S",public_copy/"H"
    write_json(public_copy/"D/C.json",dict(budget="base"))
    write_json(public_copy/"D/U.json",dict(c="base",u="base"))
    write_json(s/"decision.json",dict(c="base",u="base",winner="base"))
    verify._decision("S",s,[dict(mode="budget",method="base")],[])
    pairs = [dict(mode="budget",candidate="base",reference=m,families=5,failures=0,reference_failures=0,
                  upper_level=1-.05/3,mean=-.01,upper=-.005) for m in verify.stats.RULES["H"]["primary"]]
    result = dict(winner="base",required=10,**verify.stats.decide_h(pairs,"base",required=10))
    write_json(public_copy/"H.protocol.json",dict(winner="base", power=dict(required=10)))
    write_json(h/"decision.json",result)
    verify._decision("H",h,[],pairs)
    write_json(h/"decision.json",dict(result,required=6))
    with pytest.raises(ValueError,match="power plan"):
        verify._decision("H",h,[],pairs)
    write_json(h/"decision.json",dict(result,superiority=True))
    with pytest.raises(ValueError,match="H decision"):
        verify._decision("H",h,[],pairs)
    write_json(s/"decision.json",dict(c="base",u="base",winner="other"))
    with pytest.raises(ValueError,match="S decision"):
        verify._decision("S",s,[dict(mode="budget",method="base")],[])
