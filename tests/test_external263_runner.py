"""Exercise the study 263 fit/test boundary without data files or trained models."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from research.external263 import run


@pytest.fixture
def sandbox(monkeypatch):
    state = SimpleNamespace(roles=[], released=False, replicas=[], shift=0.)

    def part(task, j, role, info):
        state.roles.append(role)
        if role == 2 and not state.released:
            pytest.fail("Test role opened before validation was verified")
        assert (task, j) == ("icu", 0) and role in (0, 1, 2)
        row = np.arange(40)
        return np.column_stack((row/40, np.full(40, role))), row % 2, row, row

    class Synthetic:
        def fit_family(self, x, y, *, eval_set, validation_entities, policies, **kwargs):
            v, _ = eval_set
            assert np.all(x[:, 1] == 0) and np.all(v[:, 1] == 1)
            _, halves = run.native.halves(v, validation_entities)
            # Run the real fit_paths serializer, including both prediction digests.
            path = SimpleNamespace(get_params=lambda: {"depth": 1}, n_estimators_=1,
                                   rules_=np.array([1]), parents_=np.array([0]),
                                   encoder_=SimpleNamespace(fold_=np.arange(len(x)) % 5),
                                   thresholds_=[], levels_=np.zeros((1, 14)),
                                   values_=np.array([1.]), intercept_=0.)
            return {k: SimpleNamespace(validation_fold_=halves, estimators_=[path],
                        dictionary_={}, calibration_=[{"weights": [1.]}], n_estimators_=1,
                        merge_error_=0., tables_=SimpleNamespace(terms=[]),
                        decision_function=lambda a: a[:, 0]+state.shift)
                    for k in policies}

    def native(task, j, method, grid, info, replica):
        state.replicas.append(replica)
        x, _, _, _ = run.data.part(task, j, 0, info)
        run.data.part(task, j, 1, info)
        return x, {"traces": [{"b": 0., "w": 1.}]}, 1, {}, {}

    monkeypatch.setattr(run.data, "part", part)
    monkeypatch.setattr(run, "WeaveBoost", Synthetic)
    monkeypatch.setattr(run, "StrandBoost", Synthetic)
    monkeypatch.setattr(run, "prepare_native", native)
    return state


def job(method, stage, expected=None):
    return run.job(("icu", 0, method), {"cats": []}, [{"depth": 1}], stage, expected)


@pytest.mark.parametrize("method", ["weave", "strand", *run.l.LIBS])
def test_select_reads_training_and_validation_only(sandbox, method):
    item = job(method, "select")
    assert sandbox.roles == [0, 1]
    assert set(item) == {"key", "fit", "cpu"} and item["key"] == ["icu", 0, method]
    assert item["fit"] and item["cpu"] >= 0


@pytest.mark.parametrize("stage", ["score", "replay"])
@pytest.mark.parametrize("change", ["calibration", "validation", "native"])
def test_changed_fit_refused_before_any_test_read(sandbox, stage, change):
    method = "catboost" if change == "native" else "weave"
    snapshot = json.loads(run.encode(job(method, "select")["fit"]))
    sandbox.roles.clear()
    if change == "calibration":
        snapshot["halves"][0]["weights"][0] = .999
    elif change == "validation":
        sandbox.shift = .125
    else:
        snapshot["traces"][0]["w"] = 1.1
    with pytest.raises(ValueError, match="Validation trajectories, weights or model changed"):
        job(method, stage, snapshot)
    assert sandbox.roles == [0, 1]
    if change == "native":
        assert sandbox.replicas == ["fit", "replay" if stage == "replay" else "fit"]


def test_matching_fit_allows_one_test_read_and_reproducible_scores(sandbox):
    snapshot = json.loads(run.encode(job("strand", "select")["fit"]))
    sandbox.released = True
    sandbox.roles.clear()
    score = job("strand", "score", snapshot)
    assert sandbox.roles == [0, 1, 2]
    assert score["distinct_ids"] == 32 and set(score["results"]) == {"strand", "tree"}
    assert score["results"]["strand"]["score"]["units"] == 40
    sandbox.roles.clear()
    assert run.encode(job("strand", "replay", snapshot)) == run.encode(score)
    assert sandbox.roles == [0, 1, 2]
