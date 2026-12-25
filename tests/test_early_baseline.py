import json
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
import pytest

pytest.importorskip("lightgbm")
from boostpaths import early_core as ec, early_archive as arc, temporal_core as c

ROOT = Path("results/043")


@pytest.mark.parametrize("world", ec.WORLDS)
def test_shift_isolation_and_old_generator(world):
    seed = ec.seed_for(1, world, 0)
    blocks = ec.futures(world, seed)
    for k,j in (("test",6),("h0",7)):
        ref = c.draw(world, len(blocks[k].y), seed+j)
        for field in ("X","y","p"):
            np.testing.assert_array_equal(getattr(ref,field), getattr(blocks[k],field))
    ref = blocks["h0"]
    for k, column, delta in (("noise",9,1.25),("far",0,1.25),("near",0,.625)):
        expected = ref.X.copy()
        expected[:,column] += delta
        np.testing.assert_array_equal(expected, blocks[k].X)
    np.testing.assert_array_equal(np.sort(ref.X,axis=0), np.sort(blocks["dependence"].X,axis=0))
    np.testing.assert_array_equal(ref.y, blocks["noise"].y)
    np.testing.assert_array_equal(ref.p, blocks["noise"].p)
    for a,b in (("h0","concept"),("far","joint")):
        np.testing.assert_array_equal(blocks[a].X, blocks[b].X)
        assert np.any(blocks[a].y!=blocks[b].y)
    assert not np.array_equal(ec.new_x(seed,blind=True)["test"], blocks["test"].X)


def test_pilot_fixed_before_confirmation():
    rows = c.table(ROOT/"pilot.csv")
    rule = json.loads((ROOT/"pilot.json").read_bytes())
    assert len(rows)==18 and rule==ec.pilot_rule(rows)
    assert rule["reps"] == 32 and rule["continue44"]
    for r in rows:
        assert float(r["R"]) == pytest.approx(float(r["free_risk_change"])-float(r["conservative_risk_change"]))
        assert float(r["reserve"]) == pytest.approx((float(r["free_reserve"])+float(r["conservative_reserve"]))/2)
    seeds = [ec.seed_for(p,w,r) for p in range(4) for w,r in arc.history_keys()]
    assert len(set(seeds))==len(seeds)


def test_calibration_has_no_ranking_or_future_input():
    seed = ec.seed_for(0, "business", 4)
    past = ec.past("business",seed)
    clean = {k:past[k] for k in ("train","tune","cal")}
    a = ec.candidate(clean,"free",seed,2)
    b = ec.candidate(dict(clean, test=None, validation=None, far=None),"free",seed,2)
    assert a.fingerprint()==b.fingerprint()
    cal = past["cal"]
    assert abs(ec.c.tm.metrics(cal.y, a.z(cal.X,"offset"))["calibration"])<1e-6
    assert a.params["slope"][1]>=.05
    assert a.val == min(a.losses)


def test_rebuild_043_effects_from_individual_periods():
    rows = c.table(ROOT/"metrics.csv.gz")
    assert len(rows)==96*7*11
    lookup = {(r["world"],int(r["rep"]),r["method"],r["period"]):r for r in rows}
    pairs = []
    for w,i in arc.history_keys():
        scores = []
        for profile in ec.PROFILES:
            obs = [lookup[w,i,profile+"_slope",k] for k in ("train","validation","test","far")]
            t,v,e,h = [float(r["loss"]) for r in obs]
            assert all(float(r["auc"])==float(lookup[w,i,profile+"_raw",r["period"]]["auc"]) for r in obs)
            scores.append([pstdev([t,v,e,h]), abs(h-e), e, h, -float(obs[-1]["auc"])])
        pairs.append(np.subtract(scores[1],scores[0]))
    summary = json.loads((ROOT/"summary.json").read_bytes())["conservative_slope_minus_free_slope"]
    boot = np.random.default_rng(43001)
    matrix = np.array(pairs).reshape(3,32,5)
    index = boot.integers(32,size=(20000,3,32))
    upper = np.quantile(matrix[np.arange(3)[None,:,None],index].mean(axis=(1,2)), .99, axis=0)
    for j,key in enumerate(("spread","absolute","test","holdout","auc_deterioration")):
        row = summary["stats"][key]
        assert row["mean"] == pytest.approx(mean(v[j] for v in pairs))
        assert row["upper"] == pytest.approx(upper[j])
        assert row["passed"] == (upper[j] < row["threshold"])
    assert summary["stable"]
