"""Protocol tests. No data downloads or fitting required."""
from copy import deepcopy
import json

import numpy as np
import pytest

from boostpaths.crest_paths import CrestBoost
from boostpaths.crest_paths.basis import budgets
from research.crest260 import checks, effects, ledger as l, native, tables


def test_grids_and_schedule():
    doc = checks.protocol()
    assert native.design() == doc
    assert len(l.keys(doc, "native")) == 207
    assert len(l.keys(doc, "crest")) == 69
    for p in (2, 3, 5, 6, 8, 9, 15, 16, 20, 45, 80, 94):
        assert budgets(p, 8).tolist() == checks.grid(p)
    for t, j, _ in l.keys(doc, "crest"):
        for i, (d, eta, reg) in enumerate(CrestBoost.settings):
            spec = doc["grid"][t][j]["crest"][i]
            assert (spec["max_depth"], spec["learning_rate"], spec["l2"]) == (d, eta, reg)
            assert all(spec["random_state"] == doc["grid"][t][j][m][i].get(
                "random_seed" if m == "catboost" else "seed") for m in l.LIBS)


def test_validation_components_are_transitive_and_independent_of_labels():
    # 0-1 and 2-3 by profile, 1-3 and 4-5 by group.
    x = np.array([[1., 0.], [1., 0.], [1., 2.], [1., 2.], [2., 3.], [2., 4.]])
    g, assign = native.halves(x, np.array([3, 2, 6, 2, 10, 10]))
    assert len(set(g[:4])) == len(set(g[4:])) == 1
    assert assign[0] != assign[4]
    with pytest.raises(ValueError):
        native.halves(x, np.zeros(6, dtype=int))


def test_guard_against_mutated_trace():
    if not l.validation("crest").exists():
        pytest.skip("Fit logs were not generated")
    doc = checks.protocol()
    r = l.read(l.validation("crest"))
    checks.validate("crest", doc, r)
    key = next(iter(r))
    t = r[key]["fit"]["traces"][0]
    p = doc["meta"][key[0]][key[1]]["width"]
    for field, value in (("lower", 1.e15), ("compile_error", .1), ("shift", 20.)):
        altered = deepcopy(t)
        altered["solutions"]["crest"][field] = value
        with pytest.raises(ValueError):
            checks.inspect(altered, p)
    altered = deepcopy(t)
    altered["paths"][0]["kept"] = 0
    with pytest.raises(ValueError):
        checks.inspect(altered, p)
    altered = deepcopy(t)
    altered["solutions"]["scale"]["weights"][0] = 1.e-5
    with pytest.raises(ValueError):
        checks.inspect(altered, p)


def test_scale_shape_identity_and_symmetry():
    def reference(a, u, b, v):
        return [dict(task="A", fold=0, half=0, method=m, total=w,
                     tail=z, robust=.3, margin=.1) for m, w, z in
                (("base", 1., .2), ("scale", 2., .8), ("crest", a, u), ("loss", b, v))]

    def split(*args):
        return effects.decomposition(reference(*args))[0]

    assert split(.5, .15, 1., .6)["shape"] == 0.
    assert split(.5, .2, .5, .1)["magnitude"] == 0.
    assert split(0., 0., 1., .6)["magnitude"] == ""
    first = split(.5, .25, 2., .7)
    second = split(2., .7, .5, .25)
    for k in ("magnitude", "shape", "tail_change"):
        assert first[k] == -second[k]
    bad = reference(.5, .15, 1., .6)
    bad[1]["tail"] = 1.
    with pytest.raises(ValueError):
        effects.decomposition(bad)


def test_game_kind_and_exact_output_audit():
    line = (l.OLD/"sieve_evaluations.jsonl").read_bytes().splitlines()[0]
    r = json.loads(line)
    t, j, _ = r["key"]
    g = r["display"]
    p = checks.protocol()["meta"][t][j]["width"]
    measures = tables.compare_games(g, p, True)
    assert 0. <= measures["exact_fixed10"] <= 1.
    with pytest.raises(ValueError):
        tables.compare_games(g, p, False)
    with pytest.raises(ValueError):
        tables.compare_games(dict(g, kind="corrupt"), p, True)


def test_native_fit_and_detect_bad_calibration():
    if not l.LOCK.exists():
        pytest.skip("Finish both validation selections first")
    doc, rows = checks.fits()
    native_rows = {k: v for k, v in rows.items() if k[2] in l.LIBS}
    key = next(iter(native_rows))
    tr = native_rows[key]["fit"]["traces"][0]
    original = tr["w"]
    tr["w"] = -1.
    with pytest.raises(ValueError):
        checks.validate("native", doc, native_rows)
    tr["w"] = original
    tr["paths"][0]["curve"][0] += .5
    with pytest.raises(ValueError):
        checks.validate("native", doc, native_rows)
