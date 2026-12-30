"""The offline review must be testable before opening the registered panel."""
import json
import re
import shutil
import subprocess
import sys
from statistics import mean
from types import SimpleNamespace

import pytest

from research.corner251 import demo, ledger as l


def fixture(n=4):
    def run(i, j, m):
        pools = {}
        z = l.MODES.index(m)
        best = (i+j) % l.slots(m)
        soft = 2+(i+j+z) % 4
        for r, rule in enumerate(l.policies(m)):
            delta = ((3*j+i+2*z+4*r) % 7 - 3) / 1000
            k = dict(first=1, three=3, threevote=3, full=6, fullvote=6,
                     fourth=4, avgfull=6, best=soft+1).get(rule, soft)
            if rule in ("vote", "threevote", "fullvote", "boot"):
                weights = [.5, .25, .25][:k] if k >= 3 else [.5, .5]
                weights += [0.]*(k-len(weights))
            elif rule in ("avgfull", "mean"):
                weights = [1./k]*k
            else:
                slot = 3 if rule == "fourth" else best % k
                weights = [float(t == slot) for t in range(k)]
            pools[rule] = dict(loss=.4+delta, brier=.12+delta, auc=.81-delta,
                               trees=8+z+r, cpu=.05*z+r, frac=.25+delta,
                               fixed10=.82-delta, free10=.71-delta,
                               weights=weights, slot=1+weights.index(max(weights)))
        return dict(pools=pools, best=best)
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
    for group, left, right in (("first", "first", "first"), ("vote", "vote", "vote"),
                               ("direct", "vote", "best")):
        assert [(p["model"], p["left"], p["right"]) for p in data["families"][group]] == [
            (m, left, right) for m in l.LIBS]
    assert data["overall"]["first"]["corner"]["trees"] == 8
    assert data["overall"]["first"]["corner"]["cpu"] == 0


def test_aggregate_before_voting_and_correct_holm_families():
    d = fixture(10)
    for i, obj in enumerate(d.values()):
        for model, runs in obj["models"].items():
            for j, run in enumerate(runs):
                for rule, pool in run["pools"].items():
                    loss = .5
                    if model != "corner":
                        loss = (.4, .4, .8)[j] if i < {"lightgbm":9, "xgboost":8}.get(model, 10) else .3
                    pool["loss"] = loss
    groups = payload(demo.render(d))["families"]
    for rows in groups.values():
        assert [x["wins"] for x in rows] == [10, 9, 8]
        assert [x["p"] for x in rows] == [2/1024, 22/1024, 112/1024]
        assert [x["holm"] for x in rows] == [6/1024, 44/1024, 112/1024]
        assert [x["holm9"] for x in rows] == [18/1024, 132/1024, 336/1024]
        assert rows[2]["delta"] == pytest.approx(.8*(-.1/3)+.2*.2)


def test_claim_requires_every_gate_including_direct():
    d = fixture(12)
    for obj in d.values():
        for m in l.CORE:
            for run in obj["models"][m]:
                for policy in ("first", "vote", "best"):
                    run["pools"][policy].update(loss=.4 if m == "corner" else .5,
                                                frac=.3, fixed10=.7,
                                                free10=.1 if m == "corner" else .6)
    flags = payload(demo.render(d))["gates"]
    assert all(all(g.values()) for g in flags.values())
    altered = d["demo00"]["models"]["catboost"][0]["pools"]
    altered["best"]["fixed10"] += .05
    altered["first"]["frac"] -= .05
    flags = payload(demo.render(d))["gates"]
    assert all(flags["vote"].values())
    assert not flags["direct"]["stability"] and flags["direct"]["concentration"]
    assert not flags["first"]["concentration"] and flags["first"]["stability"]
    # A two-sided rejection in the opposite direction cannot rescue the claim.
    for obj in d.values():
        for r in obj["models"]["xgboost"]:
            r["pools"]["best"]["loss"] = .1
    flags = payload(demo.render(d))["gates"]
    assert flags["first"]["descriptive"] and flags["vote"]["descriptive"]
    assert not flags["direct"]["descriptive"] and flags["direct"]["adjusted"]


def test_pairs_agree_with_registered_calculation_on_synthetic_losses():
    from research.corner251.tables import paired

    data = fixture(11)
    values = {(m, rule): [mean(row["pools"][rule]["loss"] for row in obj["models"][m])
                          for obj in data.values()] for m in l.MODES for rule in l.policies(m)}
    checks = paired(values, "all", list(data))
    result = payload(demo.render(data))
    for group in ("first", "vote", "direct"):
        expected = [v for v in checks if v["group"] == group]
        for observed, ref in zip(result["families"][group], expected, strict=True):
            assert (observed["left"], observed["model"], observed["right"]) == (
                ref["rule"], ref["rival"], ref["right"])
            for name in ("wins", "ties", "losses", "delta", "median", "p", "holm", "holm9"):
                assert observed[name] == ref[name]


def test_ties_and_negative_examples():
    d = fixture(8)
    for obj in d.values():
        for m in l.MODES:
            for run in obj["models"][m]:
                run["pools"]["first"]["loss"] = dict(catboost=.5+9e-13, lightgbm=.1,
                                                       xgboost=.2).get(m, .5)
    a, b, c = payload(demo.render(d))["families"]["first"]
    assert a["ties"] == 8 and a["p"] == a["holm"] == 1
    assert b["losses"] == c["losses"] == 8
    assert b["holm"] == c["holm"] == 6/256
    assert b["median"] == pytest.approx(.4)


@pytest.mark.parametrize("error", ["winner", "single", "score", "missing", "extra", "script", "split",
                                   "display", "trees", "outer", "control", "slot", "missingweight",
                                   "negative", "sum", "count", "prefix", "nested", "tie"])
def test_corrupt_rows_rejected(error):
    d = fixture(1)
    run = d["demo00"]["models"]["corner"][0]
    pools = run["pools"]
    if error == "winner":
        run["best"] = 6
    if error == "single":
        d["demo00"]["models"]["shared"][0]["pools"]["vote"] = pools["full"]
    if error == "score":
        pools["three"]["loss"] = float('nan')
    if error == "missing":
        del pools["full"]
    if error == "extra":
        run["predictions"] = [0.]
    if error == "script":
        d["</script>"] = d.pop("demo00")
    if error == "split":
        d["demo00"]["models"]["corner"].pop()
    if error == "display":
        pools["full"]["free10"] = 1.01
    if error == "trees":
        pools["first"]["trees"] = 3.2
    if error == "outer":
        d["demo00"]["n"][1][2] += 1
    if error == "control":
        d["demo00"]["models"]["dry"][0]["best"] = 1
    if error == "slot":
        pools["vote"]["slot"] = 0
    if error == "tie":
        pools["mean"]["slot"] = 2
    if error == "missingweight":
        del pools["full"]["weights"]
    if error == "negative":
        pools["threevote"]["weights"] = [.8, -.1, .3]
    if error == "sum":
        pools["vote"]["weights"][0] += .01
    if error == "count":
        pools["first"]["weights"] = [.8, .2]
    if error == "prefix":
        pools["boot"]["weights"].append(0.)
    if error == "nested":
        for r in ("boot", "vote", "matched", "mean"):
            pools[r]["weights"] = [.4, .3, .2, .1]
    with pytest.raises(ValueError):
        demo.render(d)


def test_cli_create_once_and_verify_without_real_archive(monkeypatch, tmp_path):
    d = fixture()
    path = tmp_path / 'Review.html'
    monkeypatch.setitem(sys.modules, 'research.corner251.tables', SimpleNamespace(interactive=lambda: d))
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
        selectedOptions:[{textContent:'sample'}],value:({metric:'loss',rep:'all',sort:'id',mass:'400'})[id]||''};
      return elements[id];
    }};
    const keys=['loss','brier','auc','trees','cpu','frac','fixed10','free10'];
    document.getElementById('payload').textContent=JSON.stringify(%s);
    """ % json.dumps(payload(html.encode()))
    checks = """
    const check=ok=>{if(!ok)throw new Error('Review check failed')};
    const verdicts=['summary','families','quality','contrast','profiles','selection','example'];
    const valid=ids=>ids.every(id=>$(id).innerHTML&&!/NaN|undefined|Infinity|null/.test($(id).innerHTML));
    check(valid(verdicts));
    // Check the slider against explicit row reweighting on a fine grid.
    for(let i=0;i<toy.length;i++){
      $('observation').value=String(i);
      const counts=[0,0,0];
      for(let j=0;j<2000;j++){
        const u=(j+.5)/2000, expected=counts.map((_,k)=>toy.reduce((s,row,x)=>{
          const w=1+(x===i?3*u:0)-(Math.floor(x/3)===Math.floor(i/3)?u:0);
          return s+w*row[k]/6;
        },0));
        check(envelopes[i].at(u).every((a,k)=>Math.abs(a-expected[k])<1e-12));
        counts[expected.indexOf(Math.min(...expected))]++;
      }
      check(counts.every((v,k)=>Math.abs(v/2000-envelopes[i].weights[k])<.001));
      for(const u of [0,500,1000]){
        $('mass').value=String(u);showExample();
        check(valid(['example','intervals']));
      }
    }
    check(outcome.every(x=>x>0)&&Math.abs(outcome.reduce((a,b)=>a+b)-1)<1e-12);
    for(const mode of Object.keys(presets)){
      preset(mode);
      check(left===presets[mode][1]&&right===presets[mode][3]);
      check($('right').disabled===!core.includes(rival));
      for(const key of keys){
        $('metric').value=key;
        for(const split of ['all','0','1','2']){
          $('rep').value=split;
          update();
          const rep=split==='all'?[0,1,2]:[Number(split)];
          for(const row of rows){
            const expected=rep.reduce((s,j)=>s+panel[row.t].models[method][j].pools[left][key]-
              panel[row.t].models[rival][j].pools[right][key],0)/rep.length;
            check(Math.abs(row.d-expected)<1e-12);
          }
          check(sign===(['auc','fixed10','free10'].includes(key)?-1:1));
          check(valid(['detail','comparison','byrule','chart','ruleinfo']));
        }
      }
    }
    for(const m of methods){
      $('method').value=m;$('method').onchange();
      for(const r of policies[m]){
        $('left').value=r;update();
        check(method===m&&left===r&&valid(['detail','comparison','byrule','chart','ruleinfo']));
      }
    }
    $('rep').value='all';$('metric').value='loss';
    for(const [id,list] of Object.entries(families)) for(const x of list){
      preset(id,x.model);
      const observed=comparison();
      check(Math.abs(observed.avg-x.delta)<1e-12 && x.wins===observed.w && x.losses===observed.l);
    }
    """
    child = subprocess.run(["node", "--v8-pool-size=1", "-"], input=mock+js+checks, text=True, encoding="utf-8",
                           capture_output=True, timeout=20)
    assert child.returncode == 0, child.stderr
