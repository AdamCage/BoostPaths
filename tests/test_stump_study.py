"""055. Pairing of design, masking and isolated interventions."""

import gzip
import json

import numpy as np
import pytest

from boostpaths.mechanism_design import WORLDS, sample
from boostpaths import stump_study as study


def test_common_histories():
    draws = [sample(w, 9) for w in WORLDS]
    x, y, q, p = draws[0]
    assert x.shape == (128, 8) and q.shape == (4096, 8)
    for i, (train, labels, test, prob) in enumerate(draws):
        np.testing.assert_array_equal(train[:, :4], x[:, :4])
        np.testing.assert_array_equal(test[:, :4], q[:, :4])
        assert ((prob > 0) & (prob < 1)).all()
        if i < 3:
            np.testing.assert_array_equal(labels, y)
            np.testing.assert_array_equal(prob, p)
    assert (draws[2][0][:, 4:] == x[:, 0:1]).all()
    assert draws[3][1].sum() == 4
    with pytest.raises(ValueError):
        sample("unknown", 1)


def test_one_history():
    rows = study.experiment(("duplicate", 10))
    assert len(rows) == len(set(r["method"] for r in rows)) == 16
    base = rows[0]
    for r in rows:
        assert len(r["choices"]) == 40 and r["loss0"] == base["loss0"]
        mode = r["method"]
        if "_at" in mode:
            t = int(mode.split("_at")[1])
            assert r["choices"][: t - 1] == base["choices"][: t - 1]
            if r["choices"][t - 1] == base["choices"][t - 1]:
                assert r["loss40"] == base["loss40"]
        elif mode.endswith("_mask") and not r["fallback"] and not r["length_gap"]:
            assert not r["mismatch"]


def test_held_out_risk():
    p = np.array([0.1, 0.4, 0.9])
    z = np.log(p / (1 - p))
    assert study.risk(z, p) == pytest.approx(-np.mean(p * np.log(p) + (1 - p) * np.log(1 - p)))
    assert study.risk(z, p) < study.risk(z + 1.0, p)
    assert np.isfinite(study.risk(np.array([1e4, -1e4, 0]), p))


def test_corrupt_rows(tmp_path):
    with pytest.raises(ValueError):
        study.summarize([])
    row = study.experiment(("regular", 12))[0]
    row["repeats"] = 12_000
    with gzip.open(tmp_path / "paths.jsonl.gz", "wt") as stream:
        stream.write(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="Invalid training path"):
        study.verify(tmp_path)
