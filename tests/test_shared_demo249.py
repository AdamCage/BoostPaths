"""The offline review must be testable before opening the registered panel."""
import json
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from research.shared249 import demo, ledger as l


def fixture(n=4):
    def run(i, j, m):
        pools = {}
        for r, rule in enumerate(l.policies(m)):
            z = l.MODES.index(m)
            delta = ((3*j+i+2*z+4*r) % 7 - 3) / 1000
            pools[rule] = dict(loss=.4+delta, brier=.12+delta, auc=.81-delta,
                               trees=8+z+r, cpu=.05*z+r, frac=.25+delta,
                               fixed10=.82-delta, free10=.71-delta)
        return dict(pools=pools, best=(i+j) % 6 if m in l.CORE else 0)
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
    assert 'Холма' in html and 'Общий лимит поиска' in html and '@@DATA@@' not in html
    assert not re.search(r'https?:|\bsrc=|\bfetch\(|\bimport\(', html)
    ids = set(re.findall(r' id="(\w+)"', html))
    assert set(re.findall(r"\$\('(\w+)'\)", html)) <= ids
    data = payload(b)
    assert data["panel"] == d
    assert data["rules"] == list(l.RULES) and data["methods"] == list(l.MODES)
    assert [(p["model"], p["rule"]) for p in data["main"]] == [(m, "first") for m in l.LIBS]
    assert [(p["model"], p["rule"]) for p in data["secondary"]] == [
        (m, r) for r in ("three", "full") for m in l.LIBS]
    assert [p["model"] for p in data["variants"]] == [m for m in l.MODES if m not in l.CORE]
    assert len(data["variants"]) == 5
    assert data["overall"]["first"]["shared"]["trees"] == 8
    assert data["overall"]["first"]["shared"]["cpu"] == 0


def test_aggregate_before_voting_and_correct_holm_families():
    d = fixture(10)
    for i, obj in enumerate(d.values()):
        for model, runs in obj["models"].items():
            for j, run in enumerate(runs):
                for rule, pool in run["pools"].items():
                    # The policy offsets must cancel inside every comparison.
                    offset = l.RULES.index(rule)*.1
                    loss = .5
                    if model != "shared":
                        loss = (.4, .4, .8)[j] if i < {"lightgbm":9, "xgboost":8}.get(model, 10) else .3
                    pool["loss"] = loss+offset
    p = payload(demo.render(d))
    assert [x["wins"] for x in p["main"]] == [10, 9, 8]
    assert [x["p"] for x in p["main"]] == [2/1024, 22/1024, 112/1024]
    assert [x["holm"] for x in p["main"]] == [6/1024, 44/1024, 112/1024]
    assert p["main"][2]["delta"] == pytest.approx(.8*(-.1/3)+.2*.2)
    assert [x["wins"] for x in p["secondary"]] == [10,9,8]*2
    assert [x["holm"] for x in p["secondary"]] == [12/1024,88/1024,224/1024]*2
    assert all(x["holm"] == 10/1024 for x in p["variants"])
    assert [x["holm"] for x in p["both"]] == [12/1024,88/1024,224/1024]*2
    assert [x["holm"] for x in p["cpu"]] == [6/1024,44/1024,112/1024]
    assert p["gates"]["first"]["descriptive"] is False
    assert p["gates"]["cpu"]["adjusted"] is False


def test_joint_claim_needs_both_checks_and_both_explanation_metrics():
    d = fixture(12)
    for obj in d.values():
        for m in l.CORE:
            for run in obj["models"][m]:
                for policy in ("first", "cpu"):
                    run["pools"][policy].update(loss=.4 if m == "shared" else .5,
                                                frac=.3, fixed10=.7,
                                                free10=.1 if m == "shared" else .6)
    flags = payload(demo.render(d))["gates"]
    assert all(all(row.values()) for row in flags.values())
    altered = d["demo00"]["models"]["shared"][0]["pools"]
    altered["cpu"]["fixed10"] -= .05
    altered["first"]["frac"] += .05
    p = payload(demo.render(d))
    for rule in ("cpu", "first"):
        assert p["gates"][rule]["descriptive"] and p["gates"][rule]["adjusted"]
        assert p["gates"][rule]["concentration"] == (rule == "cpu")
        assert p["gates"][rule]["stability"] == (rule == "first")
    # A two-sided rejection in the opposite direction cannot rescue the claim.
    for obj in d.values():
        for r in obj["models"]["shared"]:
            r["pools"]["cpu"]["loss"] = .9
    flags = payload(demo.render(d))["gates"]
    assert flags["first"]["descriptive"] and not flags["cpu"]["descriptive"]
    assert flags["cpu"]["adjusted"]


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


@pytest.mark.parametrize("error", ["winner", "single", "score", "missing", "extra", "script", "split",
                                   "display", "trees", "outer", "control"])
def test_corrupt_rows_rejected(error):
    d = fixture(1)
    run = d["demo00"]["models"]["shared"][0]
    if error == "winner":
        run["best"] = 6
    if error == "single":
        d["demo00"]["models"]["common"][0]["pools"]["cpu"] = run["pools"]["full"]
    if error == "score":
        run["pools"]["three"]["loss"] = float('nan')
    if error == "missing":
        del run["pools"]["full"]
    if error == "extra":
        run["predictions"] = [0.]
    if error == "script":
        d["</script>"] = d.pop("demo00")
    if error == "split":
        d["demo00"]["models"]["joint"].pop()
    if error == "display":
        run["pools"]["full"]["free10"] = 1.01
    if error == "trees":
        run["pools"]["first"]["trees"] = 3.2
    if error == "outer":
        d["demo00"]["n"][1][2] += 1
    if error == "control":
        d["demo00"]["models"]["scout"][0]["best"] = 1
    with pytest.raises(ValueError):
        demo.render(d)


def test_cli_create_once_and_verify_without_real_archive(monkeypatch, tmp_path):
    d = fixture()
    path = tmp_path / 'Review.html'
    monkeypatch.setitem(sys.modules, 'research.shared249.tables', SimpleNamespace(interactive=lambda: d))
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
    for(const mode of ['libs','controls','matched','three','full']){
     preset(mode);
     check($('right').disabled===(mode==='controls'));
     check(right===left&&right===({libs:'first',controls:'first',matched:'cpu',three:'three',full:'full'})[mode]);
     for(const m of methods.filter(q=>q!=='shared'&&core.includes(q)!==ablating)){
       rival=m;
       for(const key of keys){
         $('metric').value=key;
         for(const split of ['all','0','1','2']){
           $('rep').value=split;
           update();
           const rep=split==='all'?[0,1,2]:[Number(split)];
           for(const row of rows){
             const expected=rep.reduce((s,j)=>s+panel[row.t].models.shared[j].pools[left][key]-
               panel[row.t].models[m][j].pools[right][key],0)/rep.length;
             check(Math.abs(row.d-expected)<1e-12);
           }
           check(sign===(['auc','fixed10','free10'].includes(key)?-1:1));
           check(!/NaN|undefined|Infinity/.test($('detail').innerHTML+$('methods').innerHTML));
         }
       }
     }
    }
    preset('libs');$('left').value='earlier';$('right').value='later';update();
    check(left==='earlier'&&right==='later');
    check(!/NaN|undefined|Infinity/.test(['summary','quality','contrast','diagrams','result','budget',
      'combined','secondary','info','variants'].map(i=>$(i).innerHTML).join('')));
    check($('diagrams').innerHTML.match(/<svg/g).length===4);
    preset('libs');$('rep').value='all';$('metric').value='loss';
    for(const x of [...main,...cpu,...secondary]){
      rival=x.model; $('left').value=x.rule; $('right').value=x.rule; update();
      const observed=comparison(rival);
      check(Math.abs(observed.avg-x.delta)<1e-12 && x.wins===observed.w && x.losses===observed.l);
    }
    """
    subprocess.run(["node", "--v8-pool-size=1", "-"], input=mock+js+checks, text=True, encoding="utf-8",
                   capture_output=True, check=True, timeout=20)
