"""Reconstruct the archived contrasts independently of the training driver."""
import csv
import json
from pathlib import Path

import numpy as np

from boostpaths import cohorts, worlds


def _read(folder, name):
    with (folder / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _archive_scores(folder, sources, columns, stage):
    rows = _read(folder, "metrics.csv")
    for w, source in enumerate(sources):
        sims = source in worlds.WORLDS
        n = 48 if sims else 8
        if not sims:
            _, y = cohorts.load(source)
        with np.load(folder / f"{source}.npz") as archive:
            scores = archive["logits"]
        assert scores.shape == (n, columns, 2048 if sims else 150)
        for r in range(n):
            seed = stage * 1_000_000 + 10_000 * w + 10 * r
            batch = [s for s in rows if s["source"] == source and int(s["repeat"]) == r]
            assert [int(s["column"]) for s in batch] == list(range(columns))
            assert all(int(s["seed"]) == seed for s in batch)
            if sims:
                test = worlds.generate(source, 2048, seed + 1)
                labels = {"test": test.y, "expected": test.p}
            else:
                labels = {"test": y[np.random.default_rng(seed).permutation(len(y))[700:850]]}
            for key, target in labels.items():
                pred = scores[r]
                # Direct positive/negative class losses, independent of the runner.
                loss = np.mean(target * np.logaddexp(0., -pred)
                               + (1.-target) * np.logaddexp(0., pred), axis=1)
                np.testing.assert_allclose(loss, [float(s[key]) for s in batch], atol=1e-14,
                                           rtol=0.)
            yield source, r, batch, loss


def test_026_archived_logits_and_choices():
    folder = Path("results/026")
    summary = json.loads((folder / "summary.json").read_bytes())
    tuning = _read(folder, "tuning.csv")
    events = _read(folder, "events.csv")
    assert len(tuning) == 176 * 16
    assert len(events) == 176 * 3
    effects = []
    for source, r, rows, losses in _archive_scores(folder, worlds.WORLDS + cohorts.DATASETS, 8, 26):
        grid = [s for s in tuning if s["source"] == source and int(s["repeat"]) == r]
        for row in rows:
            if row["policy"] == "fixed":
                assert int(row["index"]) == (0 if row["mode"] == "standard" else 2)
            else:
                options = [s for s in grid if s["mode"] == row["mode"]]
                assert [int(s["index"]) for s in options] == list(range(4))
                chosen = min(options, key=lambda s: float(s["validation"]))
                assert row["index"] == chosen["index"] and chosen["selected"] == "1"
                assert sum(int(s["selected"]) for s in options) == 1
        if source in worlds.WORLDS:
            fixed = {s["mode"]: v for s, v in zip(rows, losses, strict=True)
                     if s["policy"] == "fixed"}
            effects.append(fixed["history"] - fixed["zero"])
    assert len(effects) == 144
    np.testing.assert_allclose(np.mean(effects), summary["primary"]["mean"], atol=1e-14)
