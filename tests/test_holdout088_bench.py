"""088 checks use artificial inputs only. Never open the held-out panel."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from itertools import product
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import expit
from scipy.stats import t, ttest_ind

pytest.importorskip("lightgbm")
pytest.importorskip("xgboost")

from research import holdout088
from research.holdout088 import bench


def _synthetic(task, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(128, 5))
    y = (rng.random(len(x)) < expit(x[:, 0] + x[:, 1] * x[:, 2])).astype(np.int8)
    return x[:96], y[:96], x[96:], y[96:]


@pytest.fixture
def fake_panel(monkeypatch, tmp_path):
    panel = SimpleNamespace(tasks=lambda: ["one", "two"], load_split=_synthetic)
    monkeypatch.setattr(holdout088, "panel", panel, raising=False)
    monkeypatch.setattr(bench, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(bench, "ROOT", tmp_path / "out")
    bench.CACHE.mkdir()
    return panel


@pytest.fixture
def fake_costs(monkeypatch):
    # One overrun, one capped trajectory, one exact-budget pair.
    calls = []

    def fake(name, seed, x, y, test):
        calls.append((name, seed))
        i = (seed - 88011) // 100
        raw = test[:, 0] + i / 2
        cost = dict(compact=0.25, pulse=0.08, catboost=0.125, lightgbm=0.001, xgboost=0.10,
                    trees=0.12 if i == 0 else 0.14)[name]
        extra = dict(searches=1, chosen=0) if name in ("pulse", "compact") else {}
        if name == "compact":
            extra["kinds"] = {}
        return raw, dict(seed=seed, split_hash=bench.run.digest(np.array([seed])),
                         raw_hash=bench.run.digest(raw), cpu=cost, predict=0.001,
                         rounds=[2, 1], weights=[0.6, 0.4], **extra)

    monkeypatch.setattr(bench, "member", fake)
    return calls


def test_budget_overshoot_cap_and_replay(fake_panel, fake_costs, monkeypatch):
    rows = bench.group("one", 88011, "stub")
    assert [m for m, _ in fake_costs[:6]] == bench.order("one", 88011)
    by_name = {r["model"]: r for r in rows}
    assert by_name["compact"]["members"] == 1
    assert by_name["pulse"]["members"] == 3
    assert by_name["trees"]["excluded_cpu"] == 0.14
    assert by_name["trees"]["first"] == by_name["trees"]["ensemble"]
    assert by_name["lightgbm"]["members"] == 16
    assert by_name["catboost"]["members"] == 2
    assert by_name["catboost"]["cpu"] == 0.25
    assert by_name["xgboost"]["members"] == 2
    _, _, test, yt = fake_panel.load_split("one", 88011)
    z = ((test[:, 0] + 0.5) + test[:, 0]) / 2
    expected = (np.logaddexp(0, z) - yt * z).mean()
    assert by_name["catboost"]["ensemble"]["logloss"] == pytest.approx(expected)

    fit = bench.member

    def slower(*args):
        raw, d = fit(*args)
        return raw, dict(d, cpu=8.0)

    monkeypatch.setattr(bench, "member", slower)
    before = len(fake_costs)
    bench.group("one", 88011, "stub", by_name)
    assert len(fake_costs) == 2 * before
    # Both the single fit and the CPU-limited ensemble must be identical.
    for stage in ("first", "ensemble"):
        changed = deepcopy(by_name)
        changed["catboost"][stage]["logloss"] += 0.01
        with pytest.raises(ValueError, match=stage):
            bench.group("one", 88011, "stub", changed)
    # Even the discarded attempt must be reproduced.
    by_name["trees"]["attempts"][-1]["raw_hash"] = "0" * 64
    with pytest.raises(ValueError, match="raw_hash"):
        bench.group("one", 88011, "stub", by_name)


def test_tampered_pairing_and_stopping(fake_panel, fake_costs):
    original = bench.group("two", 88011, "stub")
    for kind in ("missing", "extra", "limit", "data", "split", "second", "timing", "cutoff", "metric"):
        rows = deepcopy(original)
        tree = next(r for r in rows if r["model"] == "trees")
        if kind == "missing":
            rows.pop()
        if kind == "extra":
            rows.append(rows[0])
        if kind == "limit":
            tree["limit"] += 0.01
        if kind == "data":
            tree["data_hash"] = "1" * 64
        if kind == "split":
            tree["attempts"][0]["split_hash"] = "2" * 64
        if kind == "second":
            tree["attempts"][1]["split_hash"] = "2" * 64
        if kind == "timing":
            tree["attempts"][1]["cpu"] = tree["excluded_cpu"] = 0.12
        if kind == "cutoff":
            tree["attempts"].pop()
            tree["excluded_cpu"] = 0
        if kind == "metric":
            tree["ensemble"]["auc"] = 1.1
        with pytest.raises(ValueError):
            bench.audit(rows, [("two", 88011)], "stub")
    with pytest.raises(ValueError, match="protocol"):
        bench.group("two", 88011, "other")
    compact = next(r for r in original if r["model"] == "compact")
    compact["attempts"][0]["kinds"] = {"spectral": 1}
    with pytest.raises(ValueError, match="direction"):
        bench.audit(original, [("two", 88011)], "stub")


def test_source_and_method_inventory(fake_panel, monkeypatch):
    monkeypatch.setattr(bench, "_source_hash", lambda path: "f" * 64)
    lock = bench.signature()
    assert lock["tasks"] == fake_panel.tasks()
    assert lock["methods"] == ["compact", "pulse", "trees", "catboost", "lightgbm", "xgboost"]
    assert lock["seeds"] == [88011, 88012, 88013]
    assert (lock["width"], lock["size"], lock["cap"]) == (25, 2000, 16)
    assert {
        "src/boostpaths/compact.py", "src/boostpaths/compact_kernel.py", "src/boostpaths/shapley.py",
        "src/boostpaths/pulse.py", "research/validation078/bench.py", "research/holdout088/panel.py",
        "research/holdout088/plan.md", "research/holdout088/bench.py",
    }.issubset(lock["files"])


def test_task_balancing_ranks_and_robust_contrasts(fake_panel, fake_costs):
    rows = []
    gaps = [-0.01, -0.02, 0.0, -0.03, 0.2]
    for i, seed in product(range(len(gaps)), bench.SEEDS):
        for r in bench.group(str(i), seed, "stub"):
            r["n_test"] += 50000 if i == 4 else 0
            r["first"]["logloss"] = 0.50 + (gaps[i] if r["model"] == "compact" else 0)
            rows.append(r)
    tables = bench.summarize(rows)
    scores = tables["effects"].query("stage == 'first'").set_index("model")
    control = scores.loc["catboost"]
    assert (tables["tasks"]["splits"] == 3).all()
    assert control.delta == pytest.approx(np.mean(gaps))
    assert control.high == pytest.approx(
        np.mean(gaps) + t.ppf(1 - 0.05 / 6, 4) * np.std(gaps, ddof=1) / np.sqrt(5))
    assert control.upper_1pct == pytest.approx(control.high + 0.005)
    assert control.wins == 3 and control.ties == 1 and control.losses == 1
    assert control.sign_p == pytest.approx(0.625)
    assert control["median"] == pytest.approx(-0.01)
    assert control.trimmed20 == pytest.approx(-0.01)
    assert control.loo_low == pytest.approx(-0.015)
    assert control.loo_high == pytest.approx(0.0425)
    assert control.worst == "4"
    assert scores.loc["compact", "mean_rank"] == pytest.approx((1 + 1 + 3.5 + 1 + 6) / 5)
    for name in ("pulse", "trees"):
        assert scores.loc[name, "level"] == pytest.approx(0.975)
        assert scores.loc[name, "high"] == pytest.approx(
            np.mean(gaps) + t.ppf(1 - 0.05 / 4, 4) * np.std(gaps, ddof=1) / np.sqrt(5))
    assert not control.upper_negative and not control.confirmed
    assert not scores.loc["pulse", "family_pass"]
    assert tables["effects"].query("stage == 'ensemble'")["confirmed"].isna().all()


def test_separate_families_and_heterogeneity_by_task(fake_panel, fake_costs):
    rows = []
    # Exact cutoffs 25, 2000 belong in the narrow, small group.
    gaps = np.array([-0.01, -0.02, -0.03, -0.06, -0.07, -0.05])
    for i, seed in product(range(len(gaps)), bench.SEEDS):
        for r in bench.group(str(i), seed, "stub"):
            model = r["model"]
            r["features"] = (25 if i < 3 else 26) + seed - 88012
            r["n_train"] = (2000 if i in (0, 1, 3) else 2001) + seed - 88012
            r["first"]["logloss"] = dict(compact=0.5 + gaps[i], pulse=0.46 + gaps[i],
                                         trees=0.55).get(model, 0.5)
            rows.append(r)
    tables = bench.summarize(rows)
    scores = tables["effects"].query("stage == 'first'").set_index("model")
    assert scores.loc["catboost", "family_pass"]
    assert scores.loc["trees", "confirmed"] and not scores.loc["trees", "family_pass"]
    assert not scores.loc["pulse", "confirmed"]

    strata = tables["strata"]
    query = "stage == 'first' and model == 'compact' and reference == 'catboost'"
    cells = strata.query(query).set_index("group")
    assert cells.loc["wide", "tasks"] == cells.loc["narrow", "tasks"] == 3
    assert cells.loc["wide", "delta"] == pytest.approx(gaps[3:].mean())
    assert cells.loc["small", "delta"] == pytest.approx(gaps[[0, 1, 3]].mean())
    assert cells.loc["small_wide", "tasks"] == 1
    assert np.isnan(cells.loc["small_wide", "low"])
    contrast = tables["heterogeneity"].query(query).set_index("right")
    wide = contrast.loc["wide"]
    ci = ttest_ind(gaps[3:], gaps[:3], equal_var=False).confidence_interval()
    assert wide.difference == pytest.approx(gaps[3:].mean() - gaps[:3].mean())
    assert (wide.low, wide.high) == pytest.approx((ci.low, ci.high))
    assert np.isnan(contrast.loc["small_wide", "high"])
    pulse = strata.query("stage == 'first' and model == 'pulse' and reference == 'catboost'")
    assert pulse.set_index("group").loc["wide", "delta"] == pytest.approx(gaps[3:].mean() - 0.04)


def test_empty_subgroups_and_tied_primary_results(fake_panel, fake_costs):
    rows = [r for task, seed in product(fake_panel.tasks(), bench.SEEDS)
            for r in bench.group(task, seed, "stub")]
    tables = bench.summarize(rows)
    empty = tables["strata"].query("group == 'wide'")
    assert (empty.tasks == 0).all() and empty.delta.isna().all()
    assert tables["heterogeneity"].difference.isna().all()
    tied = tables["effects"].query("stage == 'first' and model == 'trees'").iloc[0]
    assert tied.high == 0 and not tied.upper_negative and not tied.confirmed


def test_frozen_protocol_and_checksums(fake_panel, fake_costs, monkeypatch, tmp_path):
    # Run the CLI in a temporary namespace with a stub panel and no library fits.
    source = tmp_path / "source.py"
    source.write_bytes(b"a\r\nb\r\n")
    digest = bench._source_hash(source)
    source.write_bytes(b"a\nb\n")
    assert bench._source_hash(source) == digest
    monkeypatch.setattr(bench, "signature", lambda: dict(
        tasks=fake_panel.tasks(), files={"source": bench._source_hash(source)}))
    monkeypatch.setattr(bench, "environment", lambda: dict(python="stub"))
    monkeypatch.setattr(bench, "warm", lambda: None)
    monkeypatch.setattr(bench, "ProcessPoolExecutor", ThreadPoolExecutor)

    def cli(*args):
        monkeypatch.setattr(sys, "argv", ["bench", "--workers", "1", *args])
        bench.main()

    cli("--freeze")
    assert not fake_costs
    with pytest.raises(FileExistsError):
        cli("--freeze")
    cli("--build")
    before = len(fake_costs)
    cli()
    assert len(fake_costs) == before
    cli("--replay")
    assert len(fake_costs) == 2 * before
    assert json.loads((bench.ROOT / "checksums.json").read_bytes()) == bench.checksums()
    for table in bench.TABLES:
        assert (bench.ROOT / f"{table}.csv").exists()
    (bench.ROOT / "heterogeneity.csv").write_bytes(b"edited")
    with pytest.raises(ValueError, match="checksum"):
        cli()
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="sources"):
        cli()


def test_grouped_split_and_retry():
    x = np.repeat(np.arange(20, dtype=float), 2)[:, None]
    y = np.tile([0, 1], 20)
    tr, val = bench.previous.split(x, y, 87)
    assert not set(x[tr, 0]).intersection(x[val, 0])
    with pytest.raises(ValueError, match="nondegenerate"):
        bench.previous.split(x, np.zeros(len(x)), 87)


def test_real_adapters_on_synthetic_training_rows(fake_panel, monkeypatch):
    pytest.importorskip("numba")
    fit = bench.member

    def fixed_cost(*args):
        raw, d = fit(*args)
        return raw, dict(d, cpu=0.125)

    monkeypatch.setattr(bench, "member", fixed_cost)
    bench.warm()
    rows = bench.group("toy", 812, "stub")
    assert len(rows) == 6
    for i in range(2):
        assert len({r["attempts"][i]["split_hash"] for r in rows}) == 1
    assert any(r["first"] != r["ensemble"] for r in rows)
    for r in rows:
        assert r["members"] == 2
        assert len(r["attempts"][0]["weights"]) == 2
    bench.group("toy", 812, "stub", {r["model"]: r for r in rows})
