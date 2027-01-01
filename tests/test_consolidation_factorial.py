"""Counterfactual controls for the registered 261/262 factorial."""

import numpy as np
import pytest

from boostpaths.strand_paths import StrandBoost
from boostpaths.weave_paths import WeaveBoost
from research.consolidation import factorial as f


def fixture(temporal=False):
    rng = np.random.default_rng(266)
    x = rng.normal(size=(500, 7))
    x[:, 1] = rng.integers(1, 8, len(x))
    x[:, 3] = rng.integers(1, 41, len(x))
    x[::19, 4] = np.nan
    x[-24:, 1] = 70
    y = (x[:, 0] + .5*(x[:, 1] > 4) + rng.normal(size=len(x)) > .5).astype(int)
    g = np.arange(len(y))//2

    def role(a, b):
        result = dict(x=x[a:b], y=y[a:b], g=g[a:b])
        if temporal:
            result["time"] = g[a:b].copy()
        return result

    meta = dict(task="fixture", fold=0, family="fixture", panel="D", p=7, n=[360,116,24],
                cats=[1,3], temporal=temporal)
    return meta, role(0,360), role(360,476), x[476:]


@pytest.fixture(scope="module")
def result():
    meta, a, b, q = fixture()
    reports, models = f.fit_fold(meta, a, b, rounds=5, patience=3)
    return meta, a, b, q, reports, models


def test_historical_cells_and_uncompensated_calibrations(result):
    meta, a, b, q, reports, models = result
    assert set(reports) == set(f.EXPECTED)
    assert set(models) == set("ABCDEFGH") | {"A_nodes","B_nodes"}
    f._require_rows(reports, meta)
    params = dict(n_estimators=5, patience=3, random_state=f.SEED)
    enc = models["A"][0]
    x, v, query = map(enc.transform, (a["x"], b["x"], q))
    kwargs = dict(eval_set=(v, b["y"]), entities=a["g"], validation_entities=b["g"],
                  cats=meta["cats"], policies=("strand","tree"))
    for left, right in [("A","D"),("B","F"),("C","G"),("E","H")]:
        defer, kappa = f.ARMS[left][:2]
        reference = (StrandBoost(**params) if left == "A" else
                     WeaveBoost(**params, defer=defer, kappa=kappa))
        joined = reference.fit_family(x, a["y"], **kwargs)
        for k, policy in [(left,"tree"),(right,"strand")]:
            m = models[k][1]
            np.testing.assert_array_equal(m.classes_, [0,1])
            np.testing.assert_allclose(m.decision_function(query), joined[policy].decision_function(query),
                                       atol=1e-10, rtol=0.)
            np.testing.assert_array_equal(m.validation_fold_, joined[policy].validation_fold_)
            assert len(m.calibration_) == 2
            assert all(set(j["fits"]) == {policy} for j in m.calibration_)
            assert [p.kappa for p in m.estimators_] == [kappa,kappa,0.,0.,0.,0.]
            assert all(p.defer == defer for p in m.estimators_)
            for r,t in zip(m.estimators_,joined[policy].estimators_,strict=True):
                np.testing.assert_array_equal(r.rules_, t.rules_)
                np.testing.assert_allclose(r.values_, t.values_, atol=1e-10, rtol=0.)
        np.testing.assert_array_equal(models[left][1].slopes_, 0.)
        assert not models[left][1].tables_.terms
        assert reports[left]["prefix_sha256"] == reports[right]["prefix_sha256"]


def test_growth_and_node_control(result):
    _, _, _, _, reports, models = result
    for name in models:
        m = models[name][1]
        r = reports[name]["growth"]
        assert r["nodes"] == r["trees"] + 2*r["splits"]
        assert 0 < r["row_depth"] <= r["max_depth"] <= 8
        assert r["wait_events"] >= r["wait_nodes"] >= r["resumed"]
        assert r["resumed_visits"] >= r["hit_row_trees"]
        assert r["resumed"] == sum(t.levels_[...,13].sum() for t in m.estimators_)
        if m.defer:
            assert 0 < r["resumed_share"] <= 1
            assert 0 < r["row_mass"] <= 1
        else:
            assert r["resumed_share"] is None
            assert r["row_mass"] == r["wait_events"] == 0
    for a,b in (("A","A_nodes"),("B","B_nodes")):
        old,short = models[a][1], models[b][1]
        for j,h in enumerate(short.calibration_):
            for i,path in enumerate(h["paths"]):
                assert path["kept"] <= old.calibration_[j]["paths"][i]["kept"]
            assert "tree" in h["fits"]
    def imbalance(tag):
        return abs(reports["A"+tag]["growth"]["nodes"]-reports["B"+tag]["growth"]["nodes"])
    assert imbalance("_nodes") < imbalance("")


def test_temporal_no_exchange_no_random_target_encoding():
    meta,a,b,_ = fixture(True)
    _,m,raw,_ = f.fit_arm(meta,a,b,f.SEED,"H",3,2)
    assert len(raw) == len(m.calibration_) == 1
    early, late = f.adapters.split_valid(b, f.SEED)
    assert max(b["time"][early]) < min(b["time"][late])
    np.testing.assert_array_equal(m.validation_fold_.astype(bool), late)
    assert all(not t.encoder_.levels_ for t in m.estimators_)
    z = b["y"].copy()
    z[late] = 1-z[late]
    _,alternate,again,_ = f.fit_arm(meta,a,dict(b,y=z),f.SEED,"H",3,2)
    assert f.paths_hash(raw) == f.paths_hash(again)
    assert m.calibration_[0]["paths"] == alternate.calibration_[0]["paths"]
    b["g"][-1] = b["g"][0]
    with pytest.raises(ValueError,match="both periods"):
        f.fit_arm(meta,a,b,f.SEED,"H",2,2)


def test_refuse_groups_and_future():
    meta,a,b,_ = fixture(True)
    bad = b["time"].copy()
    bad[0] = a["time"][-1]
    with pytest.raises(ValueError,match="Future"):
        f.fit_fold(meta,a,dict(b,time=bad),2,2)
    b["g"][0] = a["g"][0]
    with pytest.raises(ValueError,match="overlap"):
        f.fit_fold(meta,a,b,2,2)
    with pytest.raises(ValueError,match="D only"):
        f.fit_fold(dict(meta,panel="H"),a,b,2,2)


def test_factorial_contrast_convention():
    d = dict.fromkeys(f.EXPECTED, 1.)
    for k,(a,b,c,_) in f.ARMS.items():
        d[k] += a + 2*int(b>0) + 3*int(c=="strand") + 4*(a and b>0)
    effects = f.contrasts(d)
    assert effects["defer"] == 3 and effects["shrink"] == 4 and effects["tables"] == 3
    assert effects["defer*shrink"] == 4
    assert effects["B-A"] == 1 and effects["defer*shrink*tables"] == 0
    del d["A"]
    with pytest.raises(ValueError):
        f.contrasts(d)


def test_geometry_and_paired_sensitivity(result):
    from research.consolidation.factorial_stats import summaries
    _,_,_,_,reports,_ = result
    ledger, scores = [], []
    for i,(family,delta,folds) in enumerate([("f1",.2,1), ("f1",.4,2), ("f2",-.1,1)]):
        for fold in range(folds):
            for name,r in reports.items():
                item = dict(task=f"t{i}",fold=fold,family=family,method=name,status="ok",sha256="test")
                ledger.append(dict(r, **item))
                scores.append(dict(item, loss=1+(delta if name.startswith("B") else 0)))
    output = summaries(scores, ledger)
    assert len(output["growth"]) == 12
    assert len(output["node_audit"]) == 4
    assert len(output["ba_sensitivity"]) == 5
    assert output["ba_sensitivity"][0]["mean"] == pytest.approx(.1)
    assert output["ba_sensitivity"][0]["families"] == 2
    with pytest.raises(ValueError,match="Incomplete"):
        summaries(scores[:-1], ledger)


def test_lock_resume_and_tamper(tmp_path, monkeypatch):
    meta,a,b,q = fixture()
    for attr in ("HOME","PLAN","LOCK","LEDGER","MANIFEST","D_FILE"):
        monkeypatch.setattr(f,attr,tmp_path / attr)
    f.save(f.D_FILE, f.encode([meta]))
    monkeypatch.setattr(f, "plan", lambda: dict(rounds=3))
    f.save(f.PLAN, f.encode(f.plan()))
    def read(m,role):
        if role == "query":
            assert f.LOCK.exists()
            return dict(x=q)
        return {"train":a,"valid":b}[role]
    monkeypatch.setattr(f,"read",read)
    old = f.fit_fold
    monkeypatch.setattr(f,"fit_fold",lambda *a,**kw: old(*a,rounds=3,patience=2,**kw))
    monkeypatch.setattr(f,"budget",lambda _: 0)
    assert f._fit(meta)[1] == "fit"
    assert f._fit(meta)[1] == "verified"
    with pytest.raises(FileNotFoundError):
        f._predict(meta)
    with pytest.raises(ValueError):
        f.lock([])
    f.lock([meta])
    rows = f._predict(meta)
    assert [r["status"] for r in rows if r["method"].endswith("_cpu")] == ["over_budget"]*2
    f.save(f.LEDGER, b"".join(f.encode(r) for r in rows))
    f.save(f.MANIFEST, f.encode(dict(plan=f.sha(f.PLAN), lock=f.sha(f.LOCK), ledger=f.sha(f.LEDGER))))
    assert f.verify() == 12
    with pytest.raises(ValueError):
        f.save(f.LOCK,b"replacement")
    f._folder(meta).joinpath("B.pkl.z").write_bytes(b"tampered")
    with pytest.raises(ValueError,match="cache"):
        f._fit(meta)
    f.HOME.joinpath(rows[0]["filename"]).write_bytes(b"changed")
    with pytest.raises(ValueError,match="cache"):
        f.verify()
    f.LEDGER.write_bytes(f.encode(rows[0]))
    with pytest.raises(ValueError):
        f.verify(files=False)
    monkeypatch.setattr(f,"plan",lambda: dict(rounds=4))
    with pytest.raises(ValueError):
        f.require_plan()
