"""Independent checks for the local-phase study. Run with --refit to replay four histories."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import t as student

from run import designs, fingerprint, fit_one
from report import load, read
from assessment import panel, draw, HERE, GRID
from example import example
from boostpaths.local_prefix import LocalPrefixBoost

ROOT = HERE.parents[1]
KEY = ["k", "world", "n"]
MODES = set("local global matched shuffle fixed plain cv post hard post_global".split())


def all_files():
    files = [p for p in HERE.iterdir() if p.is_file() and p.name != "manifest.json"]
    for module in ("local_phase", "local_prefix", "sequential_phase"):
        files += [ROOT/"src"/"boostpaths"/(module+".py"), ROOT/"tests"/("test_"+module+".py")]
    result = {}
    for p in sorted(files):
        b = p.read_bytes()
        if p.suffix not in {".png", ".gz"}:
            b = b.replace(b"\r\n", b"\n")
        result[p.relative_to(ROOT).as_posix()] = hashlib.sha256(b).hexdigest()
    return result


def metadata():
    entries = json.loads((HERE/"manifest.json").read_text(encoding="utf-8"))
    actual = all_files()
    assert entries == actual, [k for k in set(entries) | set(actual) if entries.get(k)!=actual.get(k)]
    for p in HERE.glob("*.md"):
        for link in re.findall(r"\]\(([^)]+)\)", p.read_text(encoding="utf-8")):
            if "://" not in link and not link.startswith("#"):
                assert (p.parent/link.split("#")[0]).exists(), (p.name, link)
    print("Hashes and local links OK:", len(actual), "files")


def close(x, y):
    np.testing.assert_allclose(x, y, atol=1e-8, rtol=0.)


def series_check(series):
    info = json.loads((HERE/(series+"_inputs.json")).read_text(encoding="utf-8"))
    expected = {(k,w,n,r) for _,k,w,n,reps in designs(series) for r in range(reps)}
    assert info["files"] == fingerprint() and info["R"] == len(expected)
    t = read(series, "timing").set_index(KEY+["r"]).sort_index()
    m = read(series, "methods").set_index(KEY+["r","mode"]).sort_index()
    o = read(series, "objects").set_index(KEY+["row"]).sort_index()
    assert set(t.index)==expected and t.index.is_unique
    assert set(m.index)=={(*ix, a) for ix in expected for a in MODES} and m.index.is_unique
    assert set(o.index)=={(*ix[:3], j) for ix in expected if ix[-1]==0 for j in range(512)}
    assert o.index.is_unique and o.tau.isin(GRID).all() and o.oracle_tau.isin(GRID).all()
    assert (o.regret>=-1e-10).all() and (t.hard>=t.oracle-1e-10).all()
    close(m.risk, m.B+m.V+m.floor)
    close(m.risk, m.raw*np.repeat(t.weight.to_numpy(),len(MODES)))
    for mode in ("hard","post","cv","post_global"):
        close(m.xs(mode,level="mode").risk, t[mode])
    for name in ("local","global","post","post_global"):
        sub = m.xs(name,level="mode")
        assert np.isfinite(sub[["H","W","D","V"]]).all().all()
        close(sub.D.iloc[::2],sub.D.iloc[1::2])
    for name in ("local","global"):
        close(o[name+"_risk"].groupby(level=KEY).mean(),m.xs((0,name),level=["r","mode"]).risk)
    calc = m.groupby(level=KEY+["mode"]).risk.mean()
    stored = load(series+"_means.csv").set_index(KEY+["mode"]).risk
    close(calc,stored.loc[calc.index])
    print(series, len(t), "trainings,", len(m), "methods,", len(o), "row diagnostics OK")
    return t, m, o


def check_decisions(t,m):
    gates = load("gates.csv")
    final = load("decisions.csv")
    assert len(gates)==224 and len(final)==48
    joint = {}
    for g in gates.itertuples():
        ix = (g.k,g.world,g.n)
        family = ix+(g.family,)
        name = g.measure.removesuffix("_90")
        def column(arm):
            if arm in ("constant","random"):
                return t.loc[ix,"constant" if arm=="constant" else "random_hard"].to_numpy()
            return m.loc[ix].xs(arm,level="mode")[name].to_numpy()
        d = column(g.a)-(.9 if g.measure.endswith("_90") else 1.)*column(g.b)
        blocks = (d[::2]+d[1::2])/2
        mu, se = blocks.mean(), blocks.std(ddof=1)/8
        upper = mu+student.isf(.025,63)*se
        p = student.sf((g.limit-mu)/se,63) if se else float(mu>=g.limit)
        close([mu,upper,p],[g.delta,g.upper,g.p])
        assert (upper<g.limit)==g.passed
        joint[family] = max(p,joint.get(family,0.))
    assert len(joint)==48
    table = final.set_index(KEY+["family"])
    corrected = 0.
    passed = []
    for j,key in enumerate(sorted(joint,key=joint.get)):
        corrected = min(1.,max(corrected,(48-j)*joint[key]))
        close([joint[key],corrected],table.loc[key,["p_joint","holm"]].to_numpy(dtype=float))
        assert (corrected<.025)==table.loc[key,"passed"]
        if corrected<.025:
            passed.append(key)
    assert passed==[(1,"contrast",128,"timing")]
    print("Recomputed all 224 bounds, 48 joint tests and Holm decisions:", passed)


def check_report():
    df = load("main_effects.csv")
    text = (HERE/"README.md").read_text(encoding="utf-8").split("| Задача | Закон |")[1]
    worlds = {"Сумма":"additive", "Пары":"interaction", "Гладкий":"smooth", "Контраст":"contrast"}
    rows = [line.split("|")[1:-1] for line in text.split("\n\n")[0].splitlines() if line.startswith("| ")]
    assert len(rows)==16
    arms = [("hard","cv"),("hard","random"),("post","post_global"),("local","global")]
    for label,law,*values in rows:
        k = 1 if label.strip()=="Регрессия" else int(label)
        w = worlds[law.strip()]
        for (a,b),v in zip(arms,values,strict=True):
            d = df.query("k==@k and world==@w and a==@a and b==@b and measure=='risk'").delta.item()
            shown = float(v.strip().replace("*","").replace("−","-").replace(",","."))
            assert abs(shown-d)<.0000051, (k,w,a,b,d,v)
    print("Verified all 64 entries of the main effects table")


def extras(m):
    oracle = load("oracle-intervals.csv").query("scale=='main' and grid=='coarse' and tau==.001")
    assert len(oracle)==544
    close(oracle.groupby("n").confirmed.sum(), [85,72])
    assert len(load("observed-runs.csv"))==960 and len(load("probe_draws.csv.gz"))==512
    seq = read("sequential","draws")
    assert len(seq)==2048
    for name in ("risk","W","D","V","H"):
        a = seq.groupby(["k","world","mode"])[name].mean().unstack()
        assert ((a.sequential-a["global"])*(-1 if name=="H" else 1)>0).all()
    swap = read("swap","draws").set_index(["k","world","r"]).sort_index()
    assert len(swap)==768
    close(swap.learning+swap.reading,swap.total)
    for mode,col in (("local","local_l"),("global","global_g"),("matched","matched_g"),
                     ("post","plain_l"),("post_global","plain_g")):
        close(m.xs((128,mode),level=["n","mode"]).loc[swap.index,"risk"],swap[col])
    r = load("repeat-runs.csv")
    assert len(r)==384
    for v in load("repeat-effects.csv").query("metric=='risk'").itertuples():
        s = r[r.world==v.world]
        assert len(s)==192
        close((s[v.left]-s[v.right]).mean(),v.mean)
    close(example(),load("example.csv"))
    print("Probe, oracle counts, sequential signs, swaps, replication means and example OK")


def refit(m,o):
    for k,w in [(1,"contrast"),(2,"smooth"),(3,"interaction"),(8,"additive")]:
        te = panel("main",k,w)
        ix = (k,w,128)
        _,metrics,_,_,detail,_ = fit_one(("main",*ix,128),te,0)
        for mode,values in metrics.items():
            for field in ("risk","raw","train","H","W"):
                if field in values:
                    close(values[field],m.loc[(*ix,0,mode),field])
        close(detail[:6].T,o.loc[ix].iloc[:,1:7].to_numpy())
        x,y,seed = draw("main",k,w,0,128)
        prefix = LocalPrefixBoost(k=k,seed=seed).fit(x,y)
        close(prefix.transition(te.x),detail[0])
        print("Replayed",ix,"and all 512 prefix decisions")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit",action="store_true")
    args = parser.parse_args()
    metadata()
    t,m,o = series_check("main")
    for s in ("sizes","stress"):
        series_check(s)
    check_decisions(t,m)
    check_report()
    extras(m)
    if args.refit:
        refit(m,o)
