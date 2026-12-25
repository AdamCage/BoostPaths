"""054. Choice, completeness and accounting for reused predictions."""

import pytest

from boostpaths import budget_analysis as a


def split(task="wdbc", repeat=2):
    b = a.b
    rows = []
    i = b.NAMES.index(task)
    for s in range(5 if task in a.TASKS else 1):
        for m in b.RANDOM if s else b.METHODS:
            n = len(b.STEPS) if m in a.CFG["engines"] else 5 if m == "logit" else 1
            rows.append(
                dict(
                    method=m,
                    draw=s,
                    repeat=repeat,
                    panel=28 if i < 22 else 33,
                    task=task,
                    model_seed=b.model_seed(i, repeat, s, 3),
                    train_hash="a" * 64,
                    train_n=128,
                    label_budget=128,
                    n_positive=8,
                    n_eval=134,
                    n_independent_groups=None,
                    cv=[0.5] * n if n > 1 else [],
                    tree_count=73 if n == 9 else 0,
                    constant=[0] * n,
                    logloss=[1 / (1 + k) for k in range(n)],
                    brier=[0.32] * n,
                    auc=[0.54] * n,
                )
            )
    return rows


def test_select_only_by_inner_loss():
    rows = split()
    a.check_block(rows, "wdbc", 2)
    decisions = list(a.decisions(rows))
    assert len(decisions) == (3 + 4) * 17
    for d in decisions:
        if d["method"] == "portfolio":
            assert d["fitted"] == "extra" and d["param"] == 5
        if d["method"] == "logit":
            assert d["param"] == 0.001
        assert d["logloss"] == 1
        assert d["reused"] == int(d["draw"] > 0 and d["fitted"] not in a.b.RANDOM)


def test_limited_path_and_portfolio_reuse():
    rows = split()
    xgb = next(r for r in rows if r["method"] == "xgb")
    xgb["cv"][-2:] = [0.2, 0.1]
    d = {(d["cap"], d["draw"]): d for d in a.decisions(rows) if d["method"] == "portfolio"}
    assert d[160, 0]["fitted"] == "extra"
    assert d[640, 0]["fitted"] == d[640, 2]["fitted"] == "xgb"
    assert d[640, 2]["reused"] and d[640, 2]["param"] == 640
    assert d[1280, 0]["actual"] == 73 and d[1280, 0]["logloss"] == 1 / 9


@pytest.mark.parametrize(
    "change",
    [
        {"label_budget": 129},
        {"draw": 3},
        {"n_eval": 1},
        {"n_positive": 2},
        {"model_seed": 42},
        {"train_hash": "f" * 64},
        {"cv": [0.01]},
        {"logloss": [float("nan")] * 9},
        {"tree_count": 0},
        {"auc": [1.01] * 9},
        {"constant": [0.5] * 9},
    ],
)
def test_bad_row_rejected(change):
    rows = split()
    rows[0].update(change)
    with pytest.raises(ValueError):
        a.check_block(rows, "wdbc", 2)


def test_incomplete_block():
    rows = split("approval")
    a.check_block(rows, "approval", 2)
    with pytest.raises(ValueError):
        a.check_block(rows[:-1], "approval", 2)
    with pytest.raises(ValueError):
        a.analyze([rows])
