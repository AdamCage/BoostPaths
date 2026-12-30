"""Exercise the local correction and the exact reuse of paired 101 measurements."""
import json
import sys

from research.explain109 import run as r
from boostpaths.local_pair import LocalPairBoost
import numpy as np
import pandas as pd
import pytest


def test_full_local_prediction_used_for_oracle_and_mask(monkeypatch):
    task, seed = "checker", r.SEEDS[0]
    rng = np.random.default_rng(108)
    x = rng.random((2700, 5))
    x[:, 2:] = np.floor(3*x[:, 2:])
    y = (np.floor(x[:, 0]*8)+np.floor(x[:, 1]*8)).astype(int) % 2
    test = rng.random((38, 5))
    test[:, 2:] = np.floor(3*test[:, 2:])
    groups = np.array([3, 0, 1, 2, 1])
    val, train = np.arange(500), np.arange(500, len(x))
    inputs = x, y, test, groups, {seed: (train, val)}
    settings = {"pairs": 1}
    design = {str(seed): settings}
    local = LocalPairBoost(n_estimators=2, random_state=seed).fit(x, y, validation_indices=val)
    assert local.index_ is not None
    original = local.base_
    meta = dict(data_hash=r.digest(x, y, test), groups_hash=r.digest(groups),
                n_train=len(x), n_test=len(test), features=x.shape[1])
    base = dict(**meta, task=task, seed=seed, model=r.BASE,
                raw_hash=r.digest(original.decision_function(test)), split_hash=r.digest(train, val),
                rounds=original.rounds_.tolist(), weights=original.weights_.tolist(),
                evaluated=list(map(len, original.validation_curves_)),
                curves_hash=r.digest(*original.validation_curves_),
                explain=r.match.collect(task, seed, r.BASE, original, x, y, test, groups))
    meta.update(r.match.profile(x, y, test, r.match.design(task, x, test, groups)),
                splits={str(seed): base["split_hash"]})
    old = dict(task=task, base_hash=base["raw_hash"], raw_hash=r.digest(local.decision_function(test)),
               pairs=1, active=True, selected=local.choice_)
    monkeypatch.setattr(r, "LocalPairBoost", lambda random_state:
                        LocalPairBoost(n_estimators=2, random_state=random_state))
    row = r.explain(task, seed, base, inputs, settings)
    r.checked(json.loads(r.encode(row)), base, meta, design, old)
    assert row["active"] and row["refit"] and row["group_pair"] == [3, 0]
    e = row["explain"]
    assert e["mask_hash"] != base["explain"]["mask_hash"]
    assert e["exact_hash"] != base["explain"]["exact_hash"]
    assert e["group_error"] < 1e-10
    assert all(v["error"] < 1e-10 for v in e["oracle"].values())
    with pytest.raises(ValueError, match="106"):
        r.checked(row, base, meta, design, dict(old, raw_hash=old["base_hash"]))
    with pytest.raises(ValueError, match="106"):
        r.checked(row, base, meta, design, dict(old, selected=None))
    with pytest.raises(ValueError, match="Invalid selected"):
        r.checked(dict(row, group_pair=[-1, 0]), base, meta, design, old)


def test_either_seed_triggers_both_refits():
    assert not r.refit({"100011": {"pairs": 0}, "100014": {"pairs": 0}})
    for seed in r.SEEDS:
        assert r.refit({str(s): {"pairs": int(s == seed)} for s in r.SEEDS})


@pytest.mark.skipif(not r.match.ARCHIVE.is_file(), reason="requires archived 101 controls")
def test_reuse_and_table_replay(tmp_path, monkeypatch):
    """Simulate empty candidate lists everywhere. No fitting and no panel inputs."""
    hashes, registry, bases, _, control = r.sources(False)
    first = {t: dict(task=t, active=False, selected=None, pairs=0,
                     raw_hash=bases[t, r.SEEDS[0]]["raw_hash"],
                     base_hash=bases[t, r.SEEDS[0]]["raw_hash"]) for t in registry}
    plan = {t: {str(s): {"pairs": 0} for s in r.SEEDS} for t in registry}
    monkeypatch.setattr(r, "sources", lambda _: (hashes, registry, bases, first, control))
    monkeypatch.setattr(r, "schedule", lambda *_: plan)
    for key in ("ARCHIVE", "PROTOCOL", "MANIFEST"):
        monkeypatch.setattr(r, key, tmp_path/getattr(r, key).name)
    monkeypatch.setattr(r, "ROOT", tmp_path)
    for args in (["--freeze"], ["--build", "--workers", "1"], ["--replay", "--workers", "1"], []):
        monkeypatch.setattr(sys, "argv", ["test", *args])
        r.main()
    effects = pd.read_csv(tmp_path/"effects.csv")
    assert effects.family.value_counts().to_dict() == {"libraries": 9, "internal": 3}
    assert set(effects.model) == {r.LOCAL}
    assert (effects.loc[effects.competitor == r.BASE, "upper"] == 0).all()
    summary = pd.read_csv(tmp_path/"summary.csv").set_index("model")
    pd.testing.assert_series_equal(summary.loc[r.LOCAL], summary.loc[r.BASE], check_names=False)
    task, seed = next(iter(bases))
    base = bases[task, seed]
    row = r.explain(task, seed, base, None, plan[task][str(seed)])
    row["explain"]["mask_points"] += 1
    with pytest.raises(ValueError, match="Inactive"):
        r.checked(row, base, registry[task], plan[task], first[task])
    (tmp_path/"changes.csv").write_bytes(b"tamper")
    with pytest.raises(ValueError, match="Changed 109"):
        r.main()
