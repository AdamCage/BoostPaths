"""Use paired count grids, without training or loading any real task tables."""
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

from research.concentrate141 import combined as c


def fixture():
    rows = []
    for j, outer in enumerate(c.OUTERS):
        for i in range(20):
            g = 4+i % 3
            for k, model in enumerate((*c.ARMS, *c.LIBS)):
                # The last split contributes one hit, below one split's grid
                # after averaging. Distinct test sizes must not change weights.
                hit = int(j == 2 and k == 0)
                ll = .3 + k*.001 + i*k*.0001 + j*.002
                if model == "concentrated" and j == 2:
                    ll += .006
                rows.append(dict(task=f"t{i:02d}", model=model, outer=outer, eligible=True,
                                 n=32, n_test=100+100*i+j, groups=g, features=g+5+j,
                                 logloss=ll, brier=.1+k*.01, auc=.8-i*.01,
                                 fraction90=round((32*g+k+hit)/(64*g), 12),
                                 top3=round((80+i % 5-k+hit)/96, 12),
                                 mask_win=round((4800+2*i-k+hit)/8192, 12)))
    frame = pd.DataFrame(rows)
    return tuple(frame[frame.model.isin(keys)].reset_index(drop=True) for keys in (c.ARMS, c.LIBS))


def test_checked_each_split_and_pooled_at_task_level(monkeypatch):
    a, b = fixture()
    seen = []
    original = c.comparison.compare

    def checked(left, right):
        assert left.outer.nunique() == right.outer.nunique() == 1
        assert left.outer.iloc[0] == right.outer.iloc[0]
        seen.append(left.outer.iloc[0])
        return original(left, right)

    monkeypatch.setattr(c.comparison, "compare", checked)
    out = c.combine(a.sample(frac=1, random_state=4), b)
    assert tuple(seen) == c.OUTERS
    assert {k: len(v) for k, v in out.items()} == {
        "combined": 5, "pooled": 100, "predictive": 8, "effects": 24, "by_split": 15,
    }
    task = out["pooled"].set_index(["task", "model"]).loc["t00", "concentrated"]
    assert task.splits == 3
    assert task.top3 == pytest.approx((80+1/3)/96)
    assert task.fraction90 == pytest.approx((128+1/3)/256)
    assert task.mask_win == pytest.approx((4800+1/3)/8192)
    pooled = out["pooled"]
    np.testing.assert_array_equal(pooled["rank"], pooled.groupby("task").logloss.rank())
    combined = out["combined"].set_index("model")
    assert combined.loc["mean", "logloss"] == pytest.approx(.303+.0001*9.5)
    np.testing.assert_allclose(combined["rank"].sort_index(),
                               pooled.groupby("model")["rank"].mean().sort_index())
    rows = out["predictive"]
    test = rows[(rows.model == "concentrated") & (rows.reference == "catboost")].iloc[0]
    d = -np.arange(20)*.0002
    assert test.tasks == 20
    assert test.delta == pytest.approx(d.mean())
    assert test.high == pytest.approx(d.mean()+t.ppf(1-.05/6, 19)*d.std(ddof=1)/np.sqrt(20))
    assert test.loo_high == pytest.approx(d[:-1].mean())
    internal = rows[(rows.model == "concentrated") & (rows.reference == "mean")].iloc[0]
    assert internal.level == .95
    assert internal.delta == pytest.approx(.001-.0001*9.5)
    effect = out["effects"]
    for model in c.ARMS:
        own = effect[effect.model == model]
        for family, m in (("internal", 3), ("libraries", 9)):
            part = own[own.family == family]
            assert len(part) == m and part.tasks.eq(20).all()
            np.testing.assert_allclose(part.critical, t.ppf(1-.05/m, 19))
            assert part.family_pass.eq(part.pass_3pp.all()).all()
    for row in effect.itertuples():
        pivot = pooled.pivot(index="task", columns="model", values=row.metric)
        harm = (pivot[row.model]-pivot[row.competitor])*(1 if row.metric == "fraction90" else -1)
        assert row.harm == pytest.approx(harm.mean())
        assert row.upper == pytest.approx(harm.mean()+row.critical*harm.std(ddof=1)/np.sqrt(20))
        assert row.pass_3pp == (row.upper < .03)


@pytest.mark.parametrize("column,value", [
    ("task", "unknown"), ("outer", 131014), ("model", "concentrated"), ("eligible", False),
    ("n_test", 500), ("groups", 6), ("features", 11), ("brier", np.nan), ("auc", 1.1),
    ("top3", .811111), ("fraction90", .123456), ("mask_win", .534567),
])
def test_unpaired_or_off_grid_rejected(column, value):
    a, b = fixture()
    # Change one row from the third split to test full coverage.
    a.loc[len(a)-1, column] = value
    with pytest.raises(ValueError):
        c.combine(a, b)


def test_build_and_check_on_synthetic_tasks(tmp_path, monkeypatch):
    for frame, first, extra in zip(fixture(), (139, 140), (141, 142), strict=True):
        for series in (first, extra):
            (tmp_path / str(series)).mkdir()
        mask = frame.outer.eq(c.OUTERS[0])
        frame[mask].drop(columns="outer").to_csv(tmp_path/str(first)/"tasks.csv", index=False)
        frame[~mask].to_csv(tmp_path/str(extra)/"tasks.csv", index=False)
    monkeypatch.setattr(c, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["combined", "--build"])
    c.main()
    monkeypatch.setattr(sys, "argv", ["combined", "--check"])
    c.main()
    (tmp_path/"142"/"effects.csv").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Changed table"):
        c.main()
