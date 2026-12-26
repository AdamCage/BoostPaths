"""Audit the recorded paired experiment. Optionally replay a subset from raw generators."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.special import rel_entr, softmax
from scipy.stats import t as student, wasserstein_distance

from laws import GRID, TASKS, WORLDS, conditional, draw, evaluation
from measure import norm, decompose, w1, pair_shape, geometry
from pilot import choose
from run import CORE, designs, experiment, fit_path, replay, fingerprint
from summarize import KEYS, read

HERE = Path(__file__).resolve().parent


def table(name):
    return pd.read_csv(HERE/(name+".csv"), keep_default_na=False, na_values=[""])


def close(x,y,tol=2e-9):
    np.testing.assert_allclose(x,y,atol=tol,rtol=tol)


def digest(path):
    raw = path.read_bytes()
    if path.suffix in (".md",".csv",".py",".json"):
        raw = raw.replace(b"\r\n",b"\n")
    return hashlib.sha256(raw).hexdigest()


def all_files():
    files = sorted(p for p in HERE.iterdir() if p.is_file() and p.name!="manifest.json")
    files += [HERE.parents[1]/"src"/"boostpaths"/"phase_model.py",
              HERE.parents[1]/"tests"/"test_phase_model.py"]
    return {p.relative_to(HERE).as_posix() if p.parent==HERE else
            "../../"+p.relative_to(HERE.parents[1]).as_posix():digest(p) for p in files}


def integrity():
    saved = json.loads((HERE/"manifest.json").read_text(encoding="utf-8"))
    actual = all_files()
    for name in set(saved)|set(actual):
        assert saved.get(name)==actual.get(name),name
    links = []
    for doc in HERE.glob("*.md"):
        for link in re.findall(r"\]\(([^)]+)\)",doc.read_text(encoding="utf-8")):
            if "://" not in link and not link.startswith("#"):
                assert (HERE/link.split("#")[0]).exists(),(doc.name,link)
                links.append(link)
    print(len(actual),"hashes and",len(links),"local links OK")


def identities():
    rng = np.random.default_rng(59190)
    for k in TASKS:
        ref = evaluation("main",k,"additive")
        alt = evaluation("main",k,"interaction")
        close(np.sort(ref.floor),np.sort(alt.floor))
        close(np.sort(ref.target,axis=0),np.sort(alt.target,axis=0))
        x,y,_ = draw("sizes",k,"mixed",512,10)
        for n in (64,128,256):
            a,b,_ = draw("sizes",k,"mixed",n,10)
            close(x[:n],a)
            close(y[:n],b)
        x = rng.normal(size=(6,len(ref.x),k))
        w = rng.uniform(.25,2,size=6) if k==1 else np.ones(6)
        center = np.average(x,axis=0,weights=w)
        risk = conditional(x,ref).mean(1)
        b,v = decompose(x,ref,w,risk)
        if k==1:
            close(b.mean(),w.mean()*np.mean((center-ref.target)**2))
            close(v.mean(),np.mean(w*np.square(x-center).mean(axis=(1,2))))
        else:
            c = softmax(center,axis=-1)
            close(b.mean(),rel_entr(ref.target,c).sum(-1).mean())
            close(v.mean(),rel_entr(c,softmax(x,axis=-1)).sum(-1).mean())
            close(norm(x), norm(x+rng.normal(size=(*x.shape[:2],1))))
            close(norm(x)**2,np.mean([(x[...,i]-x[...,j])**2 for i,j in itertools.combinations(range(k),2)],0))
        # Verify the influence of upweighting a single history by finite difference.
        def point(eps):
            mass = np.ones(6)
            mass[1] += 6*eps
            mu = np.average(x,axis=0,weights=mass*w)
            return np.average(w,weights=mass)*(conditional(mu,ref)-ref.floor).mean()
        close((point(1e-5)-point(-1e-5))/2e-5,b[1]-b.mean(),1e-7)
        close(b+v,w*(risk-ref.floor.mean()))
    for n,m in [(128,1024),(64,512),(512,512),(13,100)]:
        a,b = rng.normal(size=n),rng.normal(size=m)
        close(w1(a,b),wasserstein_distance(a,b))
    p = rng.normal(size=(17,40,3))
    linear = np.arange(17)[:,None,None]*rng.normal(size=(40,3))
    close(pair_shape(p,p+linear,1.)[0],0.)
    straight = np.arange(66)[:,None,None]*np.ones((66,128,1))
    for value in (straight,straight*0):
        geom = geometry(value,64,33,65)
        close([geom[k] for k in ("H","W","S","H4","W4")],0.)
    print("Law, projection, weighted bias and variance, influence, W1 and D identities OK")


def check_series(series,refit):
    df = read(series)
    expected = list(designs(series))
    files = json.loads((HERE/f"{series}_inputs.json").read_text())
    assert files["files"]==fingerprint(),series
    tags = ["series","k","world","n","mode","switch","R"]
    assert set(df[tags].itertuples(index=False,name=None))==set(expected)
    assert len(df)==sum(key[-1] for key in expected)==files["histories"]
    assert df[tags+["r"]].duplicated().sum()==0
    assert (df.r>=0).all() and (df.r<df.R).all()
    assert np.isfinite(df.select_dtypes("number").drop(columns=["rare_risk"],errors="ignore")).all().all()
    if series=="stress":
        assert len(df[df.world=="null"])==640
        assert df.rare_risk.notna().equals(df.world=="rare")
    curve = table(series+"_curves")
    assert len(curve)==len(expected)*len(GRID)
    for prefix in ("","raw_"):
        close(curve["risk" if prefix=="" else "raw"],sum(curve[prefix+v] for v in ("B","V","floor")))
    for name in ("B","V","risk"):
        for t in (1,17,33,49,65):
            temp = df.groupby(tags)[name+str(t)].mean().sort_index()
            close(temp,curve[curve.t==t].set_index(tags)[name].sort_index())
    assert len(table(series+"_means"))==len(expected)
    assert set(df.world)==set(table(series+"_contrasts").world)
    assert set(df.world)==set(table(series+"_tails").world)
    close(df.D.to_numpy()[::2],df.D.to_numpy()[1::2])
    for key,part in df.groupby(KEYS):
        a,b = [part[part["mode"]==m].sort_values("r") for m in ("late","shrink")]
        close(a.at_switch,b.at_switch)
        close(a.pre_H,b.pre_H)
        assert not a.zero_train.any() and not b.zero_train.any()
    if refit:
        for i,k in enumerate(TASKS):
            chosen = [key for key in expected if key[1]==k]
            if series=="main":
                chosen = [key for key in chosen if key[2]==WORLDS[i%2]]
            elif series=="timing":
                chosen = [key for key in chosen if key[4] in ("frozen","frozen_reset","reset") and key[2]=="interaction"]
            elif series=="sizes":
                chosen = [key for key in chosen if key[3]==512 and key[4] in ("plain","late") and key[2]=="additive"]
            else:
                chosen = [key for key in chosen if key[2] in ("noisy","rare","null","wide_pair") and key[4]=="late"]
            for key in chosen:
                _,_,w,n,mode,switch,_ = key
                saved = df[(df.world==w)&(df.k==k)&(df.n==n)&(df["mode"]==mode)&(df.switch==switch)&(df.r<2)]
                result,_,_ = experiment(key[:-1]+(2,))
                for name in ("risk","H","W","S","D","end","stop","weight","raw","train","pre_H","H4"):
                    close(saved[name],result[name])
            x,y,seed = draw(series,k,"additive",128,1)
            te = evaluation(series,k,"additive")
            z = fit_path(x,y,te.x,k,"shrink",seed)
            close(z,replay(x,y,te.x,k,seed,"shrink",33),1e-11)
    print(series, len(expected), "arms,",len(df),"histories OK")


def decisions():
    pilot = table("pilot")
    assert len(pilot)==8 and choose(pilot.sd.max())==320
    df = read("main")
    gates = table("gates")
    assert len(gates)==80
    for g in gates.itertuples():
        sub = df[(df.k==g.k)&(df.world==g.world)]
        a = sub[sub["mode"]=="late"].sort_values("r")
        b = sub[sub["mode"]==("plain" if g.b in ("stop","constant") else g.b)].sort_values("r")
        field = g.measure.removesuffix("_90")
        field_c = {"stop":"at_switch","constant":"at_zero"}.get(g.b,field)
        diff = a[field].values-(.9 if g.measure.endswith("_90") else 1.)*b[field_c].values
        se = np.std((diff[::2]+diff[1::2])/2,ddof=1)/np.sqrt(160)
        close(g.delta,diff.mean())
        close(g.se,se)
        close(g.upper,diff.mean()+student.ppf(.975,159)*se)
        assert g.passed==(g.upper<(.01 if field=="risk" else 0))
    assert table("primary").decision.sum()==0 and table("early").decision.sum()==0
    assert table("primary").risk_shrink.sum()==5
    natural = table("natural")
    assert (natural.decision==(natural.world=="additive")).all()
    for _,part in df[df["mode"]=="plain"].groupby(["k","world"]):
        assert part.V33.mean()>part.V1.mean() and part.V65.mean()>part.V33.mean()
        assert part.B33.mean()<part.B1.mean() and part.B65.mean()<part.B33.mean()
    assert len(table("local_effects"))==88
    phase = table("phase_profile")
    for mode,total in (("plain",55),("push",2560),("late",2560)):
        fit = df[df["mode"]==mode]
        assert (fit.H<fit.pre_H).sum()==total
        assert phase[(phase["mode"]==mode)&(phase.measure=="H")].n_lower.sum()==total
    push = table("push_effects").query("b=='shrink'")
    assert push.query("measure=='risk'").passed.sum()==2
    assert (push.query("measure in ['V65','D']").delta>0).all()
    print("All 80 primary bounds and decisions OK")


def extras():
    inter = table("intervention_effects")
    assert (inter.query("measure=='repeat'").lower>.7).all()
    assert (inter.query("measure=='risk'").lower>0).all()
    means = table("separation_means")
    edges = table("separation_effects")
    df = pd.read_csv(HERE/"separation_draws.csv.gz")
    assert len(df)==10240 and len(means)==80
    for arm in ("late","shrink"):
        a = means[(means["mode"]==arm)&(means.scheme=="fixed")].sort_values(["k","world"])
        b = inter[(inter.parent==arm)&(inter.measure=="repeat")].sort_values(["k","world"])
        close(a.repeat,b.actual_repeat)
    close(edges.query("a=='folded' and b=='outside' and measure=='risk'").delta,0.)
    for m in ("H_90","D","V","W_90","risk"):
        part = edges.query("scheme=='fixed' and a=='outside' and b=='shrink' and measure==@m")
        assert len(part)==8 and (part.passed==(m!="W_90")).all()
    grid = table("grid-effects")
    for field,s in (("W",-1),("ratio",-1),("risk",1)):
        g = grid[grid.measure==field]
        assert len(g)==72 and (s*g.delta>0).all()
    assert json.loads((HERE/"grid-checks.json").read_text())["replayed"]==1280
    assert len(table("observed_runs"))==1728 and len(table("observed_pairs"))==864
    obs = table("observed_contrasts").query("left=='late' and right=='shrink' and metric=='d_engine'")
    assert len(obs)==3 and (obs.low>0).all()
    assert len(table("discovery-runs"))==19968
    checks = json.loads((HERE/"discovery-checks.json").read_text())
    for name,h in checks["sha256_LF"].items():
        assert digest(HERE/name)==h
    assert checks["max_phase_model_error"]<1e-12
    theory = table("theory_contrasts")
    assert len(theory)==40 and (theory.delta_V>0).all() and (theory.reset_delta_V<0).all()
    print("Interventions, separation, repeated grids, observed, discovery and theory checks OK")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit",action="store_true",help="Recompute selected paired fits without cached trees")
    args = parser.parse_args()
    integrity()
    identities()
    for series in ("main","timing","sizes","stress"):
        check_series(series,args.refit)
    decisions()
    extras()
