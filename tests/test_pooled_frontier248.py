"""All assignments of tiny layers versus the entire price envelope."""
from itertools import product
import numpy as np
import pytest

from boostpaths.pooled_paths.frontier import Menu,knots
from boostpaths.pooled_paths import PooledBoost
from research.pooled248 import level,records


def enumerate_scores(menu):
    # 0 stop, 1 pay for local, 2 use common. Optimize the common center
    # directly after fixing every choice, independently of any price.
    best = np.full(len(menu.local)+1,-np.inf)
    for act in product(range(3),repeat=len(menu.local)):
        use = np.array(act)==2
        k = act.count(1)
        local = menu.local[np.array(act)==1].sum()
        if use.any():
            u,q,w = menu.u[:,use],menu.q[:,use],menu.w[:,use]
            b = (w*u).sum(1)/w.sum(1)
            local += (q-w*(u-b[:,None])**2).sum(1).max()
        best[k] = max(best[k],local)
    return best


@pytest.mark.parametrize("seed",range(24))
def test_every_assignment(seed):
    r = np.random.default_rng(seed)
    m = 1+seed%6
    q = r.uniform(0.,3.,(5,m))
    menu = Menu(r.normal(size=(5,m)),q,r.lognormal(size=(5,m)),q.max(0)+r.exponential(size=m))
    lines = menu.path()
    starts = knots(lines)
    assert np.all(np.diff(starts)>=-1.e-10)
    assert len(lines)<=m+1
    assert lines[0].count==m and lines[-1].count==0
    intercepts = enumerate_scores(menu)
    # All line intersections, not just those reported by the implementation.
    grid = list(starts)+list(np.linspace(0,8,11))
    for k in range(m+1):
        for j in range(k):
            grid.append(max(0.,(intercepts[k]-intercepts[j])/(k-j)))
    for p in grid:
        best = (intercepts-p*np.arange(m+1)).max()
        assert menu.solve(p).value(p)==pytest.approx(best,abs=1.e-8)
        assert max(a.value(p) for a in lines)==pytest.approx(best,abs=1.e-8)


def test_one_parent_and_null_menu():
    menu = Menu(np.empty((0,2)),np.empty((0,2)),np.empty((0,2)),[2.,3.])
    assert knots(menu.path())==[0.,2.,3.]
    assert menu.solve(2.).count==1
    with pytest.raises(ValueError):
        menu.solve(-1.)
    with pytest.raises(ValueError):
        Menu([[1]],[[1]],[[0]],[1])


@pytest.mark.parametrize("seed",range(4))
def test_rebuild_with_fixed_memberships(seed):
    g = np.random.default_rng(seed)
    x = g.normal(size=(1600,6))
    y = (x[:,0]*x[:,1]+x[:,2]+g.normal(size=len(x))>0.).astype(int)
    model = PooledBoost(1).fit(x,y)
    summary = level.inspect(model,(x,y))
    assert summary is not None
    records.check_path(summary,dict(width=x.shape[1]))
    assert summary["reconstruction"]<1.e-8
    summary["probes"][2]["amount"] += 1.
    with pytest.raises(ValueError):
        records.check_path(summary,dict(width=x.shape[1]))
