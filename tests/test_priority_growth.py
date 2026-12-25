"""Verify all 027 interactions from the archived test-set logits."""
import csv
import json
from pathlib import Path

import numpy as np

from boostpaths import worlds


def test_027_archived_growth_interactions():
    folder = Path("results/027")
    summary = json.loads((folder / "summary.json").read_bytes())
    with (folder / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    with (folder / "interactions.csv").open(newline="", encoding="utf-8") as stream:
        pairs = list(csv.DictReader(stream))
    assert len(rows) == 144 * 24 and len(pairs) == 144 * 9
    effects = np.empty((3, 48))
    for w, source in enumerate(worlds.WORLDS):
        with np.load(folder / f"{source}.npz") as archive:
            scores = archive["logits"]
        assert scores.shape == (48, 24, 2048)
        for r in range(48):
            batch = [s for s in rows if s["source"] == source and int(s["repeat"]) == r]
            contrasts = [s for s in pairs if s["source"] == source and int(s["repeat"]) == r]
            assert [int(s["column"]) for s in batch] == list(range(24))
            seed = 27_000_000 + 10_000 * w + 10 * r
            assert all(int(s["seed"]) == seed for s in batch)
            test = worlds.generate(source, 2048, seed + 1)
            for key, target in (("test", test.y), ("expected", test.p)):
                pred = scores[r]
                loss = np.mean(target * np.logaddexp(0., -pred)
                               + (1.-target) * np.logaddexp(0., pred), axis=1)
                np.testing.assert_allclose(loss, [float(s[key]) for s in batch], atol=1e-14,
                                           rtol=0.)
            values = {(int(s["leaves"]), s["growth"], s["mode"]): v
                      for s, v in zip(batch, loss, strict=True)}
            assert len(values) == 24
            interactions = {}
            for s in contrasts:
                budget, baseline = int(s["leaves"]), s["baseline"]
                effect = [values[budget, g, "history"] - values[budget, g, baseline]
                          for g in ("leaf", "depth")]
                delta = effect[0] - effect[1]
                np.testing.assert_allclose([*effect, delta],
                                           [float(s[k]) for k in ("leaf", "depth", "interaction")],
                                           atol=1e-14, rtol=0.)
                interactions[budget, baseline] = delta
            assert len(interactions) == 9
            effects[w, r] = interactions[8, "zero"]
    rng = np.random.default_rng(27_009_999)
    draws = rng.integers(48, size=(3, 10000, 48))
    means = effects[np.arange(3)[:, None, None], draws].mean(axis=(0, 2))
    np.testing.assert_allclose([effects.mean(), *np.quantile(means, [.025, .975])],
                               [summary["primary"][k] for k in ("mean", "low", "high")],
                               atol=1e-14, rtol=0.)
