"""Offline cross-checks for the closed development inventory, no external candidates."""
import csv
from hashlib import sha256
import re

import pytest

from boostpaths import development_registry as reg
from boostpaths import early_portfolio, holdout_data, random_sources, temporal_consumer, temporal_sba


@pytest.fixture
def rows():
    return reg.read()


def test_stage_coverage(rows):
    assert reg.check(rows) == dict(
        records=72, families=58, stages=53, raw_inputs=53, raw_checked=0,
        kinds={"uci-observed": 38, "uci-constructed": 8, "credit-panel": 3,
               "simulation": 17, "fixture": 6})
    assert len({r["task"] for r in rows}) == len(rows)
    assert all(r["status"] == "development" for r in rows)
    counts = [sum(f"{i:03d}" in reg.parts(r["stages"]) for r in rows) for i in range(1, 54)]
    assert counts == [
        3, 1, 1, 1, 4, 5, 3, 3, 3, 7, 1, 3, 3, 4, 1, 1, 1, 1, 1, 2,
        3, 3, 3, 7, 7, 7, 3, 22, 22, 22, 3, 3, 20, 42, 42, 3, 3, 3, 3, 3,
        2, 4, 3, 3, 3, 2, 3, 3, 3, 3, 4, 3, 2]
    for r in rows:
        assert reg.blocked_families(rows, r["source_id"]) == [r["family_id"]]
        for alias in reg.parts(r["blocked_aliases"]):
            assert reg.blocked_families(rows, alias) == [r["family_id"]]


def test_uci_provenance_and_review(rows):
    uci = {r["task"]: r for r in rows if r["kind"].startswith("uci-")}
    assert len(uci) == len({r["reference"] for r in uci.values()}) == 46
    assert {t for t, r in uci.items() if r["kind"] == "uci-constructed"} == {
        "magic", "tictactoe", *random_sources.SYNTHETIC}
    for r in uci.values():
        assert r["license"] == "CC-BY-4.0"
        assert reg.blocked_families(rows, r["reference"].upper()) == [r["family_id"]]
        assert reg.blocked_families(rows, r["raw_sha256"]) == [r["family_id"]]
    for t in ("german", "banknote", "wine", "bank"):
        r = uci[t]
        assert sha256((reg.ROOT / r["raw_files"]).read_bytes()).hexdigest() == r["raw_sha256"]
        assert {"005","006","010","014","024","025","026"} <= set(reg.parts(r["stages"]))
    for stage, module in (("028", holdout_data), ("033", random_sources)):
        with (reg.ROOT / "results" / stage / "tasks.csv").open(encoding="utf-8") as file:
            sizes = {r["task"]: r["n"] for r in csv.DictReader(file)}
        assert set(sizes) == set(module.TASKS)
        for t, s in module._SOURCES.items():
            r = uci[t]
            assert stage in reg.parts(r["stages"]) and r["n_prepared"] == sizes[t]
            assert r["source_id"] == f"uci-{s.uci_id}"
            assert r["raw_sha256"] == s.sha256
            assert r["raw_files"] == f"{module._CACHE.as_posix()}/{s.uci_id}.csv"
            assert r["panel_sha256"] in (reg.ROOT / r["dossier"]).read_text(encoding="utf-8")
            y = "/".join(s.positive) if isinstance(s.positive, tuple) else s.positive
            assert r["positive_target"] == f"{s.target}={y}"
        digest = uci[module.TASKS[0]]["panel_sha256"]
        assert set(reg.blocked_families(rows, digest)) == {uci[t]["family_id"] for t in sizes}
    for tag in ("pilot", "tuning", "random"):
        names = {t for t, r in uci.items() if tag in reg.parts(r["review"])}
        assert names == set(holdout_data.TASKS) | set(random_sources.TASKS)
        budgets = {"128": set(), "512": set()}
        path = reg.ROOT / "research" / "scientific_review" / f"{tag}_runs.csv"
        with path.open(encoding="utf-8") as stream:
            for r in csv.DictReader(stream):
                budgets[r["budget"]].add(r["task"])
        assert budgets["128"] == names
        assert budgets["512"] == {t for t in names if int(uci[t]["n_prepared"]) >= 640}


def test_dates_and_dependencies(rows):
    panels = {r["task"]: r for r in rows if r["kind"] == "credit-panel"}
    seven, four, p = (panels[k] for k in ("sba", "sba504", "prosper"))
    assert seven["family_id"] == four["family_id"] != p["family_id"]
    assert "046" in reg.parts(seven["stages"])  # borrower exclusions only
    for r, src in ((seven, temporal_sba), (four, early_portfolio)):
        assert reg.parts(r["raw_sha256"]) == list(src._SOURCES.values())
        assert reg.parts(r["raw_files"]) == [(src._CACHE / x).as_posix() for x in src._SOURCES]
        assert r["panel_sha256"] == src.PANEL_SHA256
    assert p["license"] == "redistribution-unverified"
    assert p["raw_sha256"] == temporal_consumer.SHA256
    assert p["panel_sha256"] == temporal_consumer.PANEL_SHA256
    assert p["reference"] == temporal_consumer.URL


def test_screening_is_conservative(rows):
    text = reg.REGISTRY.with_suffix(".md").read_text(encoding="utf-8")
    links = re.findall(r"\[(\d+) [^\]]+\]\((https://doi\.org/[^)]+)\)", text)
    assert len(links) == 15
    for i, url in links:
        matched = reg.blocked_families(rows, f"uci-{i}")
        assert matched and matched == reg.blocked_families(rows, url)
    for query in ("uci 144", "uci:573", "https://doi.org/10.24432/c5qg88", "credit-g",
                  "https://archive.ics.uci.edu/dataset/522/south%2Bgerman%2Bcredit"):
        assert reg.blocked_families(rows, query) == ["uci-522"]
    assert reg.blocked_families(rows, "UCI:20", "doi:10.24432/C59012") == ["uci-2", "uci-27"]
    assert reg.blocked_families(rows, "https://archive.ics.uci.edu/static/public/95/data.csv") == ["uci-96"]
    assert reg.blocked_families(rows, "credit-add", "credit", "threshold") == ["worlds-credit"]
    assert reg.blocked_families(rows, "consumer-early", "consumer") == ["temporal-consumer"]
    assert reg.blocked_families(rows, "", "17", "unmatched") == []


@pytest.mark.parametrize("field,bad", [("status", "external"), ("code_sha256", "0"*64),
                                       ("raw_sha256", ""), ("raw_files", "../unexpected"),
                                       ("stages", "054"), ("attribution", "")])
def test_bad_row_fails_closed(rows, field, bad):
    rows[0][field] = bad
    with pytest.raises(ValueError):
        reg.check(rows)
