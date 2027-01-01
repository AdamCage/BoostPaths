"""Use a hand-built grid, independent of all research runs."""
from itertools import product
import json

import numpy as np

from boostpaths.expression_paths import ExpressionBoost
from boostpaths.expression_paths.grammar import Expression
from research.expression254.data import Dataset, Split
from research.expression254.diagnostics import diagnostics


def _grid():
    X = np.array(list(product(range(1, 5), range(1, 5), (-1, 1), (-1, 1), (0, 1))), float)
    a, b, c, d, s = X.T
    y = np.where(s, c*d > 0., a > b).astype(np.int64)
    grid = Split(X, y, None, np.arange(len(y)))
    return Dataset(grid, grid, grid, list("abcds"), np.array([True]*4+[False]),
                   truth=(("ratio", (0, 1)), ("prod", (2, 3))),
                   segment=4, thresholds=(1., 0.))


def test_conditional_recovery_and_post_stop_logs():
    data = _grid()
    model = ExpressionBoost(mode="global-FE", n_estimators=1, max_depth=2,
                            penalty=0., log_candidates=True)
    model.fit(data.train.X, data.train.y, eligible=data.eligible, force_root=data.segment,
              dictionary=[Expression(*term) for term in data.truth])
    rows = diagnostics(model, data)
    assert len(rows) == 2 and json.dumps(rows, allow_nan=False)
    for k, row in enumerate(rows):
        assert row["target"] == k and row["best_node"] == 1+3*k
        assert row["root_hits"] == row["child_hits"] == 1.
        assert row["proposed"] == row["screened"] == row["won"] == 1
        assert row["agreement"] == row["coverage"] == row["similarity"] == 1.

    # A reciprocal offers the correct fields but does not count as a literal
    # hit. Scores for a terminated suffix must never affect the retained prefix.
    model.logs_.append(model.logs_[0])
    model.logs_[0] = {0: (np.array([Expression("ratio", (1, 0)).key,
                                    Expression("prod", (2, 3)).key]), 1)}
    a, b = diagnostics(model, data)
    assert a["fields_proposed"] == a["fields_screened"] == 1
    assert a["proposed"] == a["screened"] == 0
    assert b["proposed"] == b["fields_proposed"] == 1
    assert b["screened"] == b["fields_screened"] == 0


def test_axis_and_inverted_partition_without_matching_key():
    data = _grid()
    data.segment = None
    data.truth, data.thresholds = (("axis", (2,)),), (0.,)
    x = data.train.X
    x[:, 0] = -x[:, 2]
    model = ExpressionBoost(mode="axis-local", n_estimators=1, max_depth=1, log_candidates=True)
    model.fit(x, (x[:, 2] > 0.).astype(int))
    result, = diagnostics(model, data)
    assert result["proposed"] == result["screened"] == 1
    assert result["fields_won"] == result["won"] == 0
    assert result["similarity"] == result["agreement"] == 1.
    assert result["root_hits"] is None and result["child_hits"] is None
    data.test = Split(x[:4], None, None, None)
    tiny, = diagnostics(model, data)
    assert tiny["similarity"] is None and tiny["coverage"] is None
    data.truth = ()
    assert diagnostics(model, data) == []
