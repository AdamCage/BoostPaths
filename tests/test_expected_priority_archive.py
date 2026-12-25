"""Verify 032 from saved logits independently of the booster and runner."""
import csv
import json
from pathlib import Path

import numpy as np

from boostpaths import worlds

FOLDER = Path("results/032")


def _read(name):
    with (FOLDER / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_archived_expected_contrasts():
    metrics = _read("metrics.csv")
    summary = json.loads((FOLDER / "summary.json").read_bytes())
    assert len(metrics) == 192*11
    means = {mode: np.empty((3, 64)) for mode in summary["methods"]}
    for i, world in enumerate(worlds.WORLDS):
        with np.load(FOLDER / f"{world}.npz") as archive:
            z = archive["logits"]
        assert z.shape == (64, 11, 2048)
        for r in range(64):
            batch = [s for s in metrics if s["world"] == world and int(s["repeat"]) == r]
            assert [int(s["column"]) for s in batch] == list(range(11))
            s = 32_000_000 + i*10_000 + 10*r
            test = worlds.generate(world, 2048, s+1)
            for name, target in (("test", test.y), ("expected", test.p)):
                loss = (target * np.logaddexp(0., -z[r])
                        + (1.-target) * np.logaddexp(0., z[r])).mean(axis=1)
                np.testing.assert_allclose(loss, [float(s[name]) for s in batch],
                                           atol=1e-14, rtol=0.)
            for mode in means:
                ids = [j for j, v in enumerate(batch) if v["mode"] == mode]
                n = 4 if mode in ("shuffle", "gaussian") else 1
                assert [int(batch[j]["seed"]) for j in ids] == list(range(s+2, s+2+n))
                means[mode][i, r] = loss[ids].mean()
    rng = np.random.default_rng(32_009_999)
    draws = [rng.choice(64, size=(10000, 64)) for _ in range(3)]
    for pair, row in summary["contrasts"].items():
        a, b = pair.split("_minus_")
        d = means[a] - means[b]
        boot = np.mean([d[i, idx].mean(axis=1) for i, idx in enumerate(draws)], axis=0)
        np.testing.assert_allclose([d.mean(), *np.quantile(boot, [.025, .975])],
                                   [row["mean"], row["low"], row["high"]],
                                   atol=1e-14, rtol=0.)


def test_counts_for_every_audit():
    events = _read("events.csv")
    summary = json.loads((FOLDER / "summary.json").read_bytes())
    assert len(events) == 192*4*3
    for name, result in summary["decisions"].items():
        selected = [s for s in events if s["pair"] == name]
        assert len({(s["world"], s["repeat"], s["seed"]) for s in selected}) == 192*4
        counts = {k: sum(int(s[k]) for s in selected)
                  for k in ("same", "other_split", "other_leaf", "stop")}
        assert counts == result["events"]
        assert sum(counts.values()) == result["total"]
