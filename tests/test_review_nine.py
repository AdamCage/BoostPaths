"""Verify the offline review exercise against the experiment's unrounded results."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

import pytest

from boostpaths import review_nine as review


ROOT = Path("results/020")


@pytest.fixture(scope="module")
def panels():
    html = (ROOT / "review.html").read_bytes()
    assert html == review.render()
    text = html.decode("utf-8")
    assert "__NINE_DATA__" not in text
    assert "default-src 'none'" in text
    assert not re.search(r"\b(?:src|href)\s*=|https?://", text, re.I)
    payload = json.loads(text.split('id="experiment">', 1)[1].split("</script>", 1)[0])
    assert payload["histories"] == 96
    assert len(payload["groups"]) == 3*96*2
    assert not {"p_repeat", "p_fade", "best", "switched"}.intersection(payload["fields"])
    return payload


def rows(name):
    with (ROOT / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def key(row):
    return "-".join((row["algorithm"], row["replicate"], row["law"]))


def test_all_nine_requests_and_exact_choices(panels):
    groups = panels["groups"]
    scores, choices = rows("scores"), rows("choices")
    assert len(scores) == len(groups)*9 and len(choices) == len(groups)
    assert "catboost-0-credit" in groups and "lightgbm-95-threshold" in groups
    for row in scores:
        g, i = groups[key(row)], int(row["row"])
        assert g["rows"][i] == [float(row[k]) for k in panels["fields"]]
        for scenario in ("repeat", "fade"):
            assert g["truth"][scenario]["p"][i] == float(row["p_"+scenario])
    for row in choices:
        g = groups[key(row)]
        assert len(g["rows"]) == 9
        assert g["picks"] == {m: int(row[m]) for m in review.METHODS}
        for m, i in g["picks"].items():
            values = [r[panels["fields"].index(m)] for r in g["rows"]]
            assert values.index(max(values)) == i


def test_revealed_errors_match_all_recorded_hits_and_regrets(panels):
    metrics, regrets = rows("metrics"), rows("regret")
    assert len(metrics) == len(regrets) == 1152
    for metric, regret in zip(metrics, regrets, strict=True):
        assert key(metric) == key(regret) and metric["world"] == regret["world"]
        g = panels["groups"][key(metric)]
        truth = g["truth"][metric["world"]]
        q = [r[panels["fields"].index("q")] for r in g["rows"]]
        error = [abs(a-b) for a, b in zip(q, truth["p"], strict=True)]
        best = error.index(max(error))
        assert truth["best"] == best == int(metric["best"])
        for method, pick in g["picks"].items():
            assert int(metric[method]) == int(pick == best)
            assert float(regret[method]) == error[best]-error[pick]


def test_mismatched_selection_rejected_even_with_updated_checksum(tmp_path):
    (tmp_path / "scores.csv").write_bytes((ROOT / "scores.csv").read_bytes())
    choices = rows("choices")
    choices[0]["ratio"] = str((int(choices[0]["ratio"])+1) % 9)
    target = tmp_path / "choices.csv"
    with target.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=choices[0].keys())
        writer.writeheader()
        writer.writerows(choices)
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    with pytest.raises(ValueError, match="manifest"):
        (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        review.prepare(tmp_path)
    manifest["files"]["choices.csv"] = sha256(target.read_bytes()).hexdigest()
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="maximum score"):
        review.prepare(tmp_path)
