"""Verify the offline six-path dashboard using only committed results."""

from json import JSONDecoder
from shutil import which
from statistics import mean
import subprocess

import pytest

from research.usage090 import report


@pytest.fixture(scope="module")
def published():
    raw = (report.ROOT / report.REPORT).read_bytes()
    assert report.render() == raw
    html = raw.decode("utf-8")
    assert "https://" not in html and "fetch(" not in html and "<script src=" not in html
    return JSONDecoder().raw_decode(html.split("const D=", 1)[1])[0]


def test_pairs_and_each_leave_one_out(published):
    values = {(r["task"], r["model"]): r for r in published["tasks"]}
    assert len(values) == 150
    for row in published["effects"]:
        left = "two" if row["scheme"].startswith("2") else "six"
        right = "six" if row["scheme"].endswith("6") else "two"
        diff = [values[t, row["model"]][left] - values[t, row["reference"]][right]
                for t in published["labels"]]
        assert len(diff) == 30
        assert mean(diff) == pytest.approx(row["delta"], abs=1e-11)
        assert sum(d < -1e-12 for d in diff) == row["wins"]
        assert sum(d > 1e-12 for d in diff) == row["losses"]
        omitted = [(sum(diff)-d)/29 for d in diff]
        assert min(omitted) == pytest.approx(row["loo_low"], abs=1e-11)
        assert max(omitted) == pytest.approx(row["loo_high"], abs=1e-11)


def test_separate_stress_sample_and_path_weights(published):
    assert len(published["stress"]) == 4
    for m in published["summary"]:
        rows = [r for r in published["large"] if r["model"] == m["model"]]
        assert sum(r["n_train"] + r["n_test"] for r in rows) == 376523
        for field in ("two_logloss", "six_logloss", "cpu", "peak_mib"):
            assert mean(r[field] for r in rows) == pytest.approx(m[field])
    assert len(published["paths"]) == 94
    assert published["paths"]["airservice/92011"]["rounds"][-1] == 577
    for path in published["paths"].values():
        assert len(path["rounds"]) == len(path["evaluated"]) == len(path["weights"]) == 6
        assert len(path["prior_weights"]) == 2
        for key in ("weights", "prior_weights"):
            assert min(path[key]) >= 0
            assert sum(path[key]) == pytest.approx(1.0, abs=1e-10)


@pytest.mark.skipif(not which("node"), reason="Node is optional for the interaction check")
def test_switches_without_browser():
    js = r"""
const assert=require("node:assert/strict");
const html=require("fs").readFileSync(process.argv[1],"utf8");
const fields={},stub={focus(){}};
for(const [,id] of html.matchAll(/ id="([^"]+)"/g))fields[id]={querySelector(){return stub},scrollIntoView(){}};
let handler;
const doc={getElementById(id){assert(Object.hasOwn(fields,id));return fields[id]},
 querySelectorAll(){return []},addEventListener(e,f){handler=f}};
const code=html.match(/<script>([\s\S]+?)<\/script>/)[1];
new Function("document",code)(doc);
const click=dataset=>handler({target:{closest(){return {dataset}}}});
const clean=()=>assert(!/(?:NaN|undefined|null)/.test(Object.values(fields).map(f=>f.innerHTML).join("")));
assert(fields.forest.innerHTML.includes("−0,00629"));
assert(fields.summary92.innerHTML.includes("+0,003981"));
for(const stage of ["2v2","6v6","2v6"]){
 click({stage});
 for(const pair of ["lightgbm","catboost","pulse","xgboost"]){
  click({pair});
  for(const value of ["asc","desc","name","abs"])fields.sort.onchange({target:{value}});
  const all=Array.from(fields["by-task"].innerHTML.matchAll(/data-skip="([^"]+)"/g));
  assert.equal(all.length,30);
  for(const [,skip] of all){
   click({skip});
   assert(fields.scope.innerHTML.includes("Без "+skip));
   clean();
  }
  fields.reset.onclick();
  assert(fields.scope.innerHTML.includes("Все 30"));
 }
}
click({stage:"6v6"});click({pair:"pulse"});click({skip:"gallstone"});
assert(fields.scope.innerHTML.includes("−0,000146"));
let check=0;
for(const [,task] of fields.dataset.innerHTML.matchAll(/value="([^"]+)"/g)){
 click({task,study:"90"});
 for(const [,value] of fields.seed.innerHTML.matchAll(/value="([^"]+)"/g)){
  fields.seed.onchange({target:{value}});
  assert.equal(fields.weights.innerHTML.match(/class="weight-val"/g).length,8);
  clean();check++;
 }
}
assert.equal(check,94);
click({task:"airservice",study:"92"});
assert(fields.weights.innerHTML.includes("577"));
assert(fields["path-caption"].innerHTML.includes("092"));
"""
    subprocess.run([which("node"), "-e", js, str(report.ROOT / report.REPORT)], check=True)
