"""The offline review must be testable before opening the registered panel."""
import json
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from research.pooled248 import demo, ledger as l


def fixture(n=4):
    def run(i, j, m):
        pools = {}
        for r, rule in enumerate(l.policies(m)):
            z = l.MODES.index(m)
            delta = ((3*j+i+2*z+4*r) % 7 - 3) / 1000
            pools[rule] = dict(loss=.4+delta, brier=.12+delta, auc=.81-delta,
                               trees=8+z+r, cpu=.05*z+r, frac=.25+delta,
                               fixed10=.82-delta, free10=.71-delta)
        return dict(pools=pools, best=(i+j) % 3 if m in l.CORE else 0)
    return {f"demo{i:02d}": dict(width=16, fields=10, n=[[900+i*120-j, 160+j, 300+i*90] for j in range(3)],
                                 models={m: [run(i, j, m) for j in range(3)] for m in l.MODES})
            for i in range(n)}


def payload(page):
    return json.loads(page.split(b'<script id="payload" type="application/json">')[1].split(b'</script>')[0])


def test_standalone_and_deterministic():
    d = fixture()
    b = demo.render(d)
    assert b == demo.render(dict(reversed(list(d.items()))))
    html = b.decode('utf-8')
    assert html.startswith('<!doctype html>') and html.endswith('</html>\n')
    assert 'Холма' in html and 'стягивание' in html and '@@DATA@@' not in html
    assert not re.search(r'https?:|\bsrc=|\bfetch\(|\bimport\(', html)
    ids = set(re.findall(r' id="(\w+)"', html))
    assert set(re.findall(r"\$\('(\w+)'\)", html)) <= ids
    data = payload(b)
    assert data["panel"] == d
    assert data["rules"] == list(l.RULES) and data["methods"] == list(l.MODES)
    assert [(p["model"], p["rule"]) for p in data["main"]] == [(m, "first") for m in l.LIBS]
    assert [(p["model"], p["rule"]) for p in data["secondary"]] == [
        (m, r) for r in ("best", "mean", "standard") for m in l.LIBS]
    assert [p["model"] for p in data["variants"]] == [m for m in l.MODES if m not in l.CORE]
    assert len(data["variants"]) == 11
    assert data["overall"]["joint"]["trees"] == 8
    assert data["overall"]["joint"]["cpu"] == 0


def test_aggregate_before_voting_and_correct_holm_families():
    d = fixture(10)
    for i, obj in enumerate(d.values()):
        for model, runs in obj["models"].items():
            for j, run in enumerate(runs):
                for rule, pool in run["pools"].items():
                    # Three different strata force a same-policy lookup for each side.
                    offset = {"first":0, "standard":.5, "best":.8, "mean":.4}[rule]
                    loss = .5
                    if model != "joint":
                        loss = (.4, .4, .8)[j] if i < {"lightgbm":9, "xgboost":8}.get(model, 10) else .3
                    pool["loss"] = loss+offset
    p = payload(demo.render(d))
    assert [x["wins"] for x in p["main"]] == [10, 9, 8]
    assert [x["p"] for x in p["main"]] == [2/1024, 22/1024, 112/1024]
    assert [x["holm"] for x in p["main"]] == [6/1024, 44/1024, 112/1024]
    assert p["main"][2]["delta"] == pytest.approx(.8*(-.1/3)+.2*.2)
    assert [x["wins"] for x in p["secondary"]] == [10,9,8]*3
    assert [x["holm"] for x in p["secondary"]] == [18/1024,132/1024,336/1024]*3
    assert all(x["holm"] == 22/1024 for x in p["variants"])


def test_ties_and_negative_examples():
    d = fixture(8)
    for obj in d.values():
        for m in l.MODES:
            for run in obj["models"][m]:
                run["pools"]["first"]["loss"] = dict(catboost=.5+9e-13, lightgbm=.1,
                                                       xgboost=.2).get(m, .5)
    a, b, c = payload(demo.render(d))["main"]
    assert a["ties"] == 8 and a["p"] == a["holm"] == 1
    assert b["losses"] == c["losses"] == 8
    assert b["holm"] == c["holm"] == 6/256
    assert b["median"] == pytest.approx(.4)


@pytest.mark.parametrize("error", ["winner", "single", "score", "missing", "extra", "script", "split", "display", "trees"])
def test_corrupt_rows_rejected(error):
    d = fixture(1)
    run = d["demo00"]["models"]["joint"][0]
    if error == "winner":
        run["best"] = 3
    if error == "single":
        d["demo00"]["models"]["pooled"][0]["pools"]["mean"] = run["pools"]["mean"]
    if error == "score":
        run["pools"]["standard"]["loss"] = float('nan')
    if error == "missing":
        del run["pools"]["best"]
    if error == "extra":
        run["predictions"] = [0.]
    if error == "script":
        d["</script>"] = d.pop("demo00")
    if error == "split":
        d["demo00"]["models"]["jump"].pop()
    if error == "display":
        run["pools"]["mean"]["free10"] = 1.01
    if error == "trees":
        run["pools"]["first"]["trees"] = 3.2
    with pytest.raises(ValueError):
        demo.render(d)


def test_cli_create_once_and_verify_without_real_archive(monkeypatch, tmp_path):
    d = fixture()
    path = tmp_path / 'Review.html'
    monkeypatch.setitem(sys.modules, 'research.pooled248.tables', SimpleNamespace(interactive=lambda: d))
    monkeypatch.setattr(demo, 'OUTPUT', path)
    monkeypatch.setattr(sys, 'argv', ['demo.py', '--build'])
    demo.main()
    assert path.read_bytes() == demo.render(d)
    with pytest.raises(FileExistsError):
        demo.main()
    monkeypatch.setattr(sys, 'argv', ['demo.py'])
    demo.main()
    path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='differs'):
        demo.main()


@pytest.mark.skipif(not shutil.which("node"), reason="Optional JavaScript engine unavailable")
def test_local_dashboard_controls():
    """Run the actual script on a small in-memory DOM, without using a browser profile."""
    html = demo.render(fixture()).decode()
    js = html.split('<script>')[1].split('</script>')[0]
    mock = """
    const elements={};
    const document={getElementById(id){
      if(!elements[id])elements[id]={setAttribute(){}, options:keys.map(value=>({value,textContent:value})),
        selectedOptions:[{textContent:'sample'}],value:({metric:'loss',rep:'all',sort:'id'})[id]||''};
      return elements[id];
    }};
    const keys=['loss','brier','auc','trees','cpu','frac','fixed10','free10'];
    document.getElementById('payload').textContent=JSON.stringify(%s);
    """ % json.dumps(payload(html.encode()))
    checks = """
    const check=ok=>{if(!ok)throw new Error('Review check failed')};
    for(const mode of ['libs','controls','unequal']){
     preset(mode);
     check($('right').disabled===(mode==='controls'));
     if(mode==='unequal')check(right==='best'&&left==='first');
     for(const m of methods.filter(q=>q!=='joint'&&core.includes(q)!==ablating)){
       rival=m;
       for(const key of keys){
         $('metric').value=key;
         for(const split of ['all','0','1','2']){
           $('rep').value=split;
           update();
           const rep=split==='all'?[0,1,2]:[Number(split)];
           for(const row of rows){
             const expected=rep.reduce((s,j)=>s+panel[row.t].models.joint[j].pools.first[key]-
               panel[row.t].models[m][j].pools[mode==='unequal'?'best':'first'][key],0)/rep.length;
             check(Math.abs(row.d-expected)<1e-12);
           }
           check(sign===(['auc','fixed10','free10'].includes(key)?-1:1));
           check(!/NaN|undefined|Infinity/.test($('detail').innerHTML+$('methods').innerHTML));
         }
       }
     }
    }
    preset('libs');$('rep').value='all';$('metric').value='loss';
    for(const x of [...main,...secondary]){
      rival=x.model; $('left').value=x.rule; $('right').value=x.rule; update();
      const observed=comparison(rival);
      check(Math.abs(observed.avg-x.delta)<1e-12 && x.wins===observed.w && x.losses===observed.l);
    }
    """
    subprocess.run(["node", "--v8-pool-size=1", "-"], input=mock+js+checks, text=True, encoding="utf-8",
                   capture_output=True, check=True, timeout=20)
