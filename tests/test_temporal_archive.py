"""Reproduce the 036–040 estimands from period aggregates without project code."""
import csv
import gzip
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest


WORLDS = ("consumer", "business", "proxy")
HISTORIES = list(product(WORLDS, map(str, range(24))))
HORIZONS = {36: ("h0",), 37: ("h0", "x05", "x10", "x15", "concept", "prior", "joint"),
            38: ("h0", "x15", "joint"), 39: ("h0", "x10", "x15", "joint"),
            40: ("h0", "x10", "x15", "joint")}


def _read(folder, name, *keys):
    rows = {}
    with (gzip.open if name.endswith(".gz") else open)(
            folder/name, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row.pop(k) for k in keys)
            assert key not in rows
            rows[key] = {k: float(v) for k, v in row.items()}
    return rows


def _close(a, b):
    np.testing.assert_allclose(a, b, atol=2e-13, rtol=2e-13, equal_nan=False)


def _interval(stage, actual, effects):
    rng = np.random.default_rng(stage*1000 + 1)
    sample, means = [], []
    for w, world in enumerate(WORLDS):
        x = effects[w*24:(w+1)*24]
        x = x[np.isfinite(x)]
        assert len(x)
        means.append(x.mean())
        _close(actual["worlds"][world], x.mean())
        sample.append(rng.choice(x, size=(20000, len(x))).mean(axis=1))
    low, high = np.quantile(np.mean(sample, axis=0), [.025, .975])
    assert actual["n"] == np.isfinite(effects).sum()
    _close([actual[k] for k in ("mean", "low", "high")], [np.mean(means), low, high])


def _panel(folder, stage, methods):
    keys = ("world", "rep", "method", "start")
    metrics = _read(folder, "metrics.csv.gz", *keys, "period")
    gaps = _read(folder, "gaps.csv.gz", *keys, "horizon")
    drift = _read(folder, "drift.csv", "world", "rep", "period")
    chosen = _read(folder, "histories.csv.gz", "world", "rep", "method", "horizon")
    means = _read(folder, "means.csv", "method", "horizon")
    periods = ("train", "validation", "test", *HORIZONS[stage])
    sizes = dict(zip(periods, (1600, 1000, 2000, *([2400]*len(HORIZONS[stage]))), strict=True))
    assert len(drift) == 72*len(periods)
    assert len(chosen) == 72*len(means) == 72*len(methods)*len(HORIZONS[stage])
    assert len(metrics) == 72*sum(methods.values())*len(periods)
    assert len(gaps) == 72*sum(methods.values())*len(HORIZONS[stage])
    data = {}
    for method, starts in methods.items():
        ids = [(w, r, method, str(s)) for w, r in HISTORIES for s in range(starts)]
        by_period = {}
        for period in periods:
            batch = [metrics[(*i, period)] for i in ids]
            fields = {k: np.array([s[k] for s in batch]).reshape(72, starts) for k in batch[0]}
            assert np.isfinite(list(fields.values())).all()
            _close(fields["gini"], 2*fields["auc"]-1)
            _close(fields["excess"], fields["risk"]-fields["ideal"])
            _close(fields["calibration"], fields["predicted"]-fields["rate"])
            for h, key in enumerate(HISTORIES):
                counts = drift[(*key, period)]
                assert counts["n"] == sizes[period]
                assert np.all(fields["rate"][h] == counts["events"]/counts["n"])
            by_period[period] = fields
        tr, va, te = [by_period[k] for k in periods[:3]]
        for horizon in HORIZONS[stage]:
            ho = by_period[horizon]
            t, v, e, f = losses = np.stack([s["loss"] for s in (tr, va, te, ho)])
            calculated = dict(fit=v-t, future=f-e, total=f-t, spread=losses.std(axis=0),
                              span=np.ptp(losses, axis=0), worst=losses.max(axis=0),
                              optimism=e-t, absolute=abs(f-e), auc_drop=te["auc"]-ho["auc"],
                              gini_drop=te["gini"]-ho["gini"],
                              brier_change=ho["brier"]-te["brier"],
                              bias_change=abs(ho["calibration"])-abs(te["calibration"]),
                              excess_change=ho["excess"]-te["excess"],
                              risk_change=ho["risk"]-te["risk"])
            stored = [gaps[(*i, horizon)] for i in ids]
            for k, values in calculated.items():
                _close(values.ravel(), [s[k] for s in stored])
            calculated.update(train=t, validation=v, test=e, holdout=f,
                              **{k: tr[k] for k in ("C", "A", "trees", "energy", "Cpi")})
            selected = [chosen[(*i, method, horizon)] for i in HISTORIES]
            pick = v.argmin(axis=1) if stage <= 38 else np.full(72, -1)
            np.testing.assert_array_equal(pick, [s["selected"] for s in selected])
            for k, values in calculated.items():
                answer = values[np.arange(72), pick] if stage <= 38 else values.mean(axis=1)
                _close(answer, [s[k] for s in selected])
                _close(answer.mean(), means[method, horizon][k])
            data[method, horizon] = calculated
    return data


def _pairs(folder, stage, panel, methods, summary):
    stored = _read(folder, "pairs.csv", "world", "rep", "horizon")
    profiles, counts = [], []
    for method in methods:
        base = panel[method, "h0"]

        def diff(x):
            return x[:, :, None] - x[:, None, :]

        # Directed pairs include each eligible pair exactly once, larger C first.
        eligible = ((diff(base["C"]) > 0) & (abs(diff(base["train"])) <= .006)
                    & (abs(diff(base["validation"])) <= .010))
        counts.append(eligible.sum(axis=(1, 2)))
        raw = diff(base["optimism"]) if stage == 36 else (
            diff(panel[method, "x15"]["future"]) - diff(base["future"]))
        profiles.append((raw*eligible).sum(axis=(1, 2))/np.maximum(1, counts[-1]))
    counts = np.asarray(counts)
    active = (counts > 0).sum(axis=0)
    contrast = np.full(72, np.nan)
    np.divide(np.sum(profiles, axis=0), active, out=contrast, where=active > 0)
    assert summary["pairs"] == counts.sum() and summary["groups"] == active.sum()
    assert len(stored) == (active > 0).sum()*len(HORIZONS[stage])
    for i, key in enumerate(HISTORIES):
        if active[i]:
            base = stored[(*key, "h0")]
            assert base["profiles"] == active[i] and base["pairs"] == counts[:, i].sum()
            result = base["optimism"] if stage == 36 else (
                stored[(*key, "x15")]["future"]-base["future"])
            _close(result, contrast[i])
    _interval(stage, summary["primary"], contrast)


def _treatments(folder, stage, panel, methods, summary):
    if stage == 39:
        grid = _read(folder, "validation.csv", "world", "rep", "method", "start", "profile", "trees")
        assert len(grid) == 72*3*6*5
        for i, key in enumerate(HISTORIES):
            for method in methods:
                options = [(trees, grid[(*key, method, "0", str(p), str(trees))])
                           for p in range(6) for trees in (20, 40, 60, 80, 120)]
                winner = min(range(30), key=lambda j: options[j][1]["loss"])
                assert [j for j, (_, row) in enumerate(options) if row["selected"]] == [winner]
                length, choice = options[winner]
                selected = panel[method, "x15"]
                _close(choice["loss"], selected["validation"][i, 0])
                assert selected["trees"][i, 0] <= length
    a, b = ("history", "standard") if stage == 39 else ("one", "avg64")
    stored = _read(folder, "contrasts.csv.gz", "world", "rep", "horizon", "first", "second")
    passed = True
    for k, threshold in (("spread", 0.), ("absolute", 0.), ("test", .002), ("holdout", .002)):
        delta = panel[a, "x15"][k].mean(axis=1) - panel[b, "x15"][k].mean(axis=1)
        _close(delta, [stored[(*i, "x15", a, b)][k] for i in HISTORIES])
        _interval(stage, summary["primary"][k], delta)
        passed &= summary["primary"][k]["high"] < threshold
    assert passed == summary["passed"]


@pytest.mark.parametrize("stage", [36, 37, 38, 39, 40])
def test_temporal_archive(stage):
    folder = Path(f"results/{stage:03d}")
    if not (folder/"manifest.json").exists() and not Path(f"research/{stage:03d}.md").exists():
        pytest.skip("This stage has not been released yet")
    manifest = json.loads((folder/"manifest.json").read_bytes())
    assert manifest["stage"] == stage and manifest["histories"] == 72
    for name, digest in manifest["files"].items():
        assert hashlib.sha256((folder/name).read_bytes()).hexdigest() == digest
    methods = (dict(free=8, bounded=8, conservative=8) if stage <= 38 else
               dict(standard=1, history=1, zero=1) if stage == 39 else
               dict(standard=1, zero=1, history=1, one=4, avg64=4, gaussian=4, expected=1, lightgbm=1))
    panel = _panel(folder, stage, methods)
    summary = json.loads((folder/"summary.json").read_bytes())
    if stage in (36, 37):
        _pairs(folder, stage, panel, methods, summary)
    elif stage >= 39:
        _treatments(folder, stage, panel, methods, summary)
