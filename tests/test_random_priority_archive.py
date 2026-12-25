"""Verify 031 from saved decisions and logits without the training driver."""
import csv
import json
from pathlib import Path

import numpy as np

from boostpaths import worlds

FOLDER = Path("results/031")


def _read(name):
    with (FOLDER / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_amplitude_from_counts():
    rows = _read("calibration.csv")
    assert len(rows) == 36 * 4 * 45
    counts = {}
    for row in rows:
        k = float(row["k"]) if row["k"] else None
        assert row["mode"] == ("gaussian" if k is not None else "shuffle")
        key = (row["world"], int(row["repeat"]), int(row["seed"]))
        group = counts.setdefault(k, {})
        assert key not in group
        group[key] = [int(row[e]) for e in ("same", "other_split", "other_leaf", "stop")]
    target = counts.pop(None)
    assert set(counts) == {*(j/40 for j in range(41)), 1.25, 1.5, 2.}
    for k, group in counts.items():
        assert set(group) == set(target)
        assert all(sum(group[key]) == sum(target[key]) for key in group)
    n_same = sum(v[0] for v in target.values())
    matched = min((abs(sum(v[0] for v in group.values()) - n_same), k)
                  for k, group in counts.items())
    calib = json.loads((FOLDER / "calibration.json").read_bytes())
    assert matched[1] == calib["k"]
    assert matched[0] == abs(calib["matched"]["same"] - calib["target"]["same"])


def test_expected_losses_and_task_paired_intervals():
    metrics = _read("metrics.csv")
    summary = json.loads((FOLDER / "summary.json").read_bytes())
    assert len(metrics) == 192*16
    means = {mode: np.empty((3, 64)) for mode in summary["methods"]}
    for i, world in enumerate(worlds.WORLDS):
        with np.load(FOLDER / f"{world}.npz") as archive:
            z = archive["logits"]
        assert z.shape == (64, 16, 2048)
        for r in range(64):
            batch = [s for s in metrics if s["world"] == world and int(s["repeat"]) == r]
            assert [int(s["column"]) for s in batch] == list(range(16))
            s = 31_100_000 + i*10_000 + 10*r
            test = worlds.generate(world, 2048, s+1)
            for name, target in (("test", test.y), ("expected", test.p)):
                loss = (target * np.logaddexp(0., -z[r])
                        + (1.-target) * np.logaddexp(0., z[r])).mean(axis=1)
                np.testing.assert_allclose(loss, [float(s[name]) for s in batch],
                                           atol=1e-14, rtol=0.)
            for mode in means:
                ids = [j for j, v in enumerate(batch) if v["mode"] == mode]
                n = 4 if mode in ("shuffle", "moment", "gaussian") else 1
                assert [int(batch[j]["seed"]) for j in ids] == list(range(s+2, s+2+n))
                means[mode][i, r] = loss[ids].mean()
    rng = np.random.default_rng(31_009_999)
    draws = [rng.choice(64, size=(10000, 64)) for _ in range(3)]
    for pair, row in summary["contrasts"].items():
        a, b = pair.split("_minus_")
        d = means[a] - means[b]
        boot = np.mean([d[i, idx].mean(axis=1) for i, idx in enumerate(draws)], axis=0)
        np.testing.assert_allclose([d.mean(), *np.quantile(boot, [.025, .975])],
                                   [row["mean"], row["low"], row["high"]],
                                   atol=1e-14, rtol=0.)
