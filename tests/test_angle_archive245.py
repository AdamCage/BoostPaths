"""Cross-stage reconstruction of the published 245 evidence."""
import copy
from functools import lru_cache

import pytest

from research.angle245 import audit, decisions as d, tables


@lru_cache(maxsize=1)
def inputs():
    return audit.read()


def test_frozen_winners_and_paired_refits():
    _,pool,available,picks,fits,meta = inputs()
    assert len(fits)==232 and len(set(fits)-available.keys())==166
    assert len(set(tuple(r["key"]) for r in picks.values()))==198
    assert len(meta)==18 and len(pool)==655
    assert len(set(k[:3] for k in fits))==198
    assert all(r["slots"]==["E"] for k,r in picks.items() if k[2]=="residual")
    tables.check_sidecar(picks,fits)
    key = tuple(picks["cook",243011,"angle"]["key"])
    modified = {**fits,key:copy.deepcopy(fits[key])}
    modified[key]["scores"]["pred_hash"] = "0"*64
    with pytest.raises(ValueError):
        tables.check_sidecar(picks,modified)


@pytest.mark.parametrize("name",["game","fee","geometry","logloss","counts","radii","cpu","path"])
def test_changes_to_an_archived_ensemble_are_detected(name):
    _,pool,_,picks,fits,meta = inputs()
    k = tuple(picks["year",243011,"angle"]["key"])
    r = copy.deepcopy(fits[k])
    if name=="game":
        r["game"]["hash"] = "0"*64
    elif name=="fee":
        r["tree"]["stats"]["price"] = float("inf")
    elif name=="geometry":
        r["tree"]["stats"]["continued"] = 2**40
    elif name=="logloss":
        r["scores"]["logloss"] = -1.e-7
    elif name=="counts":
        r["tree"]["stats"]["below"] += 1
    elif name=="radii":
        r["game"]["fixed"]["stable"][-1] = 33
    elif name=="cpu":
        r["ns"]["refit_ns"] = -1
    elif name=="path":
        r["rounds"] -= 1
    with pytest.raises(ValueError):
        audit.validate(k,r,meta[k[:2]],pool[k]["trial"])


def test_primary_criterion_matches_task_means():
    data = tables.tables()
    summary = data["summary"]
    at = {(r["task"],r["model"]):r["logloss"] for r in summary}
    for r in data["contrasts"]:
        m = r["rival"]
        differences = [at[t,"angle"]-at[t,m] for t in d.TASKS]
        assert r["main"]==pytest.approx(sum(differences)/3,abs=1.e-14)
        assert r["passes"]==int(sum(differences)<-3.e-12 and sum(q<-1.e-12 for q in differences)>=2)
    for task in d.TASKS:
        for mode in d.OWN:
            selected = [r for r in data["fixed"] if r["task"]==task and r["model"]==mode and r["slot"]=="E"]
            assert len(selected)==2
    for use_main in (True,False):
        tables.paired(summary,development=use_main)


@pytest.mark.parametrize("file,number",[
    ("research/245.md","0,781973"),
    ("research/angle245/theory.md","0.219700"),
])
def test_report_table_transcription(monkeypatch, file, number):
    from pathlib import Path
    from research.angle245 import verify

    assert verify.report_tables()==362
    read = Path.read_text
    def changed(path, *args, **kwargs):
        body = read(path,*args,**kwargs)
        return body.replace(number,"0.91") if path==verify.ROOT/file else body

    monkeypatch.setattr(Path,"read_text",changed)
    with pytest.raises(ValueError,match="Incorrect report cell"):
        verify.report_tables()
