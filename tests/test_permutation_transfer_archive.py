"""Rebuild all four cells of 035 from raw logits. No fitting or network access."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.model_selection import StratifiedKFold

from boostpaths import holdout_data, random_sources


ROOT = Path("results")
NEW_GROUPS = ("S0", "S1", "S2", "Z0", "Z1", "Z2")


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-14, equal_nan=False)


def test_complete_crossed_design_without_source_cache():
    expected = {}
    for stage, groups in (("028", ("F",)), ("033", NEW_GROUPS)):
        with (ROOT / stage / "tasks.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                for group in groups:
                    expected[f"{group}_{row['task']}"] = int(row["n"])
    with np.load(ROOT / "035/panel.npz", allow_pickle=False) as archive:
        assert len(archive.files) == len(expected) == 22 + 6*20
        assert set(archive.files) == set(expected)
        for key, n in expected.items():
            z = archive[key]
            assert z.shape == (2, 8, n) and np.isfinite(z).all(), key


def test_restored_profiles_without_source_cache():
    with (ROOT / "035/profiles.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 22*5 + 20*5*6
    keyed = {(r["panel"], r["task"], int(r["fold"]), r["group"]): r for r in rows}
    for task in holdout_data.TASKS:
        for f in range(5):
            entry = keyed["old", task, f, "F"]
            assert (entry["profile"], int(entry["trees"]), float(entry["strength"])) == ("", 64, .5)
    with np.load(ROOT / "033/panel.npz", allow_pickle=False) as previous:
        for task in random_sources.TASKS:
            for f in range(5):
                inner = previous[f"{task}_{f}_inner"]
                for group in NEW_GROUPS:
                    scores = inner[int(group[1]), 0 if group[0] == "S" else 3]
                    _, p, t = min((v, i, 8*(j+1)) for (i, j), v in np.ndenumerate(scores))
                    entry = keyed["new", task, f, group]
                    actual = int(entry["profile"]), int(entry["trees"]), float(entry["strength"])
                    assert actual == (p, t, (0., .5, 1.)[p % 3])


def match_profiles(tuned, previous, task, folds, panel):
    """Reconstruct profile winners and check both shared seeds and zero penalties."""
    matches = 0
    for f, (_, test) in enumerate(folds):
        losses = previous[f"{task}_{f}_inner"]
        if panel == "old":
            saved = previous[f"{task}_{f}_logits"]
            roster = (("S", 0, 3), ("Z", 0, 1))
            losses, saved = losses[None], saved[None]
        else:
            saved = previous[f"{task}_{f}_tuned"]
            roster = [(g, int(g[1]), 0 if g[0] == "S" else 3) for g in NEW_GROUPS]
        shared = {}
        for group, r, m in roster:
            scores = losses[r, m]
            assert scores.shape == (24, 16) and np.isfinite(scores).all()
            _, p, t = min((value, i, j) for (i, j), value in np.ndenumerate(scores))
            z = tuned[group][:, :, test]
            if (p, t) in shared:
                # All S and Z groups use the same eight seeds within this outer fold.
                close(z, shared[p, t])
            shared[p, t] = z
            if p % 3 == 0:
                # With no penalty all eight starts and both methods must reproduce the
                # selected model's logits in exactly the held-out row order.
                close(z, np.broadcast_to(saved[r, m], z.shape))
                matches += 1
    return matches


def run_losses(z, y):
    """Score each individual prediction before averaging the eight stochastic runs."""
    assert z.shape == (2, 8, len(y)) and np.isfinite(z).all()
    return np.logaddexp(0., z * (1.-2.*y)).mean(axis=-1)


@pytest.mark.parametrize("panel,sources,stage,base,step,seed", [
    ("old", holdout_data, "028", 28_000_000, 1_000, 35_001),
    ("new", random_sources, "033", 33_000_000, 10_000, 35_002),
])
def test_paired_transfer_with_cached_sources(panel, sources, stage, base, step, seed, monkeypatch):
    monkeypatch.setattr(sources, "urlopen", lambda *a, **k: pytest.fail("No network in archive replay"))
    if any(not (sources._CACHE / f"{s.uci_id}.csv").is_file() for s in sources._SOURCES.values()):
        pytest.skip(f"Populate {stage} source cache to verify row-level predictions")
    groups, matched = [], 0
    with (ROOT / "035/repeats.csv").open(encoding="utf-8", newline="") as stream:
        repeats = {(r["task"], r["profile"], int(r["repeat"])): r
                   for r in csv.DictReader(stream) if r["panel"] == panel}
    assert len(repeats) == (22*3*8 if panel == "old" else 20*7*8)
    with (
        np.load(ROOT / stage / "panel.npz", allow_pickle=False) as previous,
        np.load(ROOT / "034/panel.npz", allow_pickle=False) as earlier,
        np.load(ROOT / "035/panel.npz", allow_pickle=False) as crossed,
    ):
        for i, name in enumerate(sources.TASKS):
            X, y = sources.load_task(name)
            cv = StratifiedKFold(5, shuffle=True, random_state=base + step*i)
            if panel == "old":
                # 034 places avg16 between one and avg64. 035 stores just the two endpoints.
                tuned = {g: earlier[f"{g}_{name}"][[0, 2]] for g in ("S", "Z")}
                fixed = crossed["F_" + name]
            else:
                tuned = {g: crossed[f"{g}_{name}"] for g in NEW_GROUPS}
                fixed = earlier["F_" + name][[0, 2]]
            matched += match_profiles(tuned, previous, name, cv.split(X, y), panel)
            losses = {g: run_losses(z, y) for g, z in {**tuned, "F": fixed}.items()}
            for g, matrix in losses.items():
                for r, (one, avg) in enumerate(matrix.T):
                    row = repeats[name, g, r]
                    close([float(row[k]) for k in ("one", "avg64", "difference")],
                          [one, avg, one-avg])
            # Keep each S/Z choice, including repeated winners and zero penalties.
            groups.append((np.mean([losses[g] for g in tuned], axis=0), losses["F"]))
    assert matched == (99 if panel == "old" else 352)
    results = json.loads((ROOT / "035/summary.json").read_bytes())[panel]
    a, b = np.array(groups).transpose(1, 0, 2, 3)
    for label, matrix in (("tuned", a), ("fixed", b), ("change", a-b)):
        report = results[label]
        if label != "change":
            close([report["one"], report["avg64"]], matrix.mean(axis=(0, 2)))
        effects = matrix[:, 0] - matrix[:, 1]
        close(report["by_seed"], effects.mean(axis=0))
        per_task = effects.mean(axis=1)
        assert report["level"] == (.95 if label == "change" else .975)
        percentiles = (2.5, 97.5) if label == "change" else (1.25, 98.75)
        # Draw once per whole task. Paired changes are formed before resampling.
        draws = np.random.default_rng(seed).choice(per_task, (40_000, len(per_task))).mean(axis=1)
        close([report["mean"], report["low"], report["high"]],
              [per_task.mean(), *np.percentile(draws, percentiles)])
        assert report["wins"] == np.count_nonzero(per_task < -1e-14)
        assert report["ties"] == np.count_nonzero(abs(per_task) <= 1e-14)
        assert report["losses"] == np.count_nonzero(per_task > 1e-14)
        assert set(report["loo"]) == set(sources.TASKS)
        for i, name in enumerate(sources.TASKS):
            close(report["loo"][name], np.delete(per_task, i).mean())
