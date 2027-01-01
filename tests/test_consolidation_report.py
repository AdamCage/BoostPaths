"""The offline report must work before D and consume only explicitly named score ledgers."""
import csv
import json
from pathlib import Path
import shutil

import pytest

from research.consolidation import report, statistics


def _write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def _fake(tmp_path, fixed=False):
    for k in ("studies.jsonl", "lineage.csv"):
        shutil.copy(report.OUT/k, tmp_path/k)
    for name in ("D", "factorial", "S", "H"):
        path = tmp_path/name
        panel = "D" if name == "factorial" else name
        modes = ["budget", "short", "long", "numeric"] if name=="D" else (
            ["factorial"] if name=="factorial" else ["budget"])
        methods = list("ABCDEFGH") if name=="factorial" else (
            ["weave262"] if name=="S" else ["catboost","lightgbm","xgboost","weave262","axis131"])
        if fixed and name in ("S","H"):
            methods.append("weave262-fixed")
        data = []
        for k, mode in enumerate(modes):
            for j, method in enumerate(methods[:-1] if mode=="numeric" else methods):
                for i in range(10):
                    for fold in (0, 1):
                        data.append(dict(origin="new", panel=panel, task="trial-"+str(i), family="u"+str(i//2),
                            fold=fold, method=method, mode=mode, p=2+i, temporal=False, grouped=False,
                            categorical=i%2==1, status="timeout" if i==3 and j==2 else "ok",
                            loss=.36+.001*((i+fold+2*j+k)%7)+.002*j+.001*k, cpu=.4+k*.55+j/12, wall=2,
                            p95=.002+j*.001, rss=16, auc=.5, ap=.4, brier=.25, tail=.1, ece=.05))
        statistics.summarize(data, panel, path)
        _write(path/"folds.csv", data)
    (tmp_path/"D/C.json").write_text(json.dumps({m:"weave262" for m in ("budget","fixed","short","long")}))
    winner = "weave262-fixed" if fixed else "weave262"
    (tmp_path/"S/decision.json").write_text(json.dumps({"winner":winner,"u":winner,"c":"weave262"}))
    (tmp_path/"H/decision.json").write_text(json.dumps({"winner":winner,"required":500,"descriptive_only":True}))


def test_history_only(tmp_path):
    _fake(tmp_path)
    (tmp_path/"H/folds.csv").write_bytes(b"DO NOT READ")
    payload = report.payload(folder=tmp_path)
    assert len(payload["cards"]) == 265 and not payload["sets"] and not payload["selected"]
    html = report.render(payload)
    assert 'script src=' not in html and "fetch(" not in html
    assert "trial-0" not in html and "DO NOT READ" not in html
    report.build(["D"], tmp_path)
    with pytest.raises(ValueError):
        report.payload(["D", "smoke"], tmp_path)


def test_combined_and_malformed(tmp_path):
    _fake(tmp_path)
    data = report.payload(["D","factorial","S","H"], tmp_path)
    assert data["decisions"]["S"]["u"] == data["decisions"]["S"]["c"]
    assert data["decisions"]["H"]["descriptive_only"]
    assert data["sets"]["S"]["tables"]["pairs"] == []
    data["cards"][0]["title"] = "</script><a>injection</a>"
    assert "</script><a>injection" not in report.render(data)
    for file in ("ranking", "folds", "pairs", "families", "tasks"):
        path = tmp_path/f"D/{file}.csv"
        raw = path.read_bytes()
        path.write_bytes(b"\n".join(raw.splitlines()[:-1]))
        with pytest.raises(ValueError):
            report.payload(["D"], tmp_path)
        path.write_bytes(raw)
    (tmp_path/"lineage.csv").write_text("study,parent,reference\n")
    with pytest.raises(ValueError):
        report.payload(folder=tmp_path)


def test_fixed_winner_separate_from_historical(tmp_path):
    _fake(tmp_path, fixed=True)
    data = report.payload(["D", "S", "H"], tmp_path)
    assert data["decisions"]["H"]["winner"] == "weave262-fixed"
    fields, *values = data["sets"]["H"]["tables"]["pairs"]
    comparisons = [dict(zip(fields, r, strict=True)) for r in values]
    assert {r["reference"] for r in comparisons if r["candidate"]=="weave262-fixed"} >= {
        "weave262", "catboost", "lightgbm", "xgboost"}
