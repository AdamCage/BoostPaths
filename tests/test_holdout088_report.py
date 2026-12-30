"""Checks for the offline 088 viewer. No training or network access."""

import json
from shutil import which
from statistics import mean
import subprocess

import pytest

from research.holdout088 import report


@pytest.fixture(scope="module")
def published():
    html = (report.ROOT / report.REPORT).read_bytes()
    assert html == report.render()
    text = html.decode("utf-8")
    assert "<script src=" not in text and "https://" not in text and "fetch(" not in text
    return json.JSONDecoder().raw_decode(text.split("const D=", 1)[1])[0]


def test_report_totals_and_pairing(published):
    splits = published["splits"]
    assert len(splits) == 540
    assert sum(r["attempts"] for r in splits.values()) == 2668
    assert sum(r["members"] for r in splits.values()) == 2587
    assert round(sum(r["spent"] for r in splits.values()), 2) == 743.80
    for r in published["tasks"]:
        rows = [splits[f"{r['task']}/{r['model']}/{s}"] for s in published["seeds"]]
        assert mean(x[r["stage"]] for x in rows) == pytest.approx(r["logloss"], abs=1e-11)
        assert mean(x["features"] for x in rows) == pytest.approx(r["features"])
        assert mean(x["train"] for x in rows) == pytest.approx(r["n_train"])
    for r in published["cost"]:
        rows = [v for k, v in splits.items() if k.split("/")[1] == r["model"]]
        assert len(rows) == 90
        assert mean(x["spent"] for x in rows) == pytest.approx(r["total_cpu"])
        assert mean(x["attempts"] > x["members"] for x in rows) == pytest.approx(r["overrun"])


def test_group_means_match_individual_tasks(published):
    losses = {(x["stage"], x["model"], x["task"]): x["logloss"] for x in published["tasks"]}
    assert len(losses) == 360 and len(published["strata"]) == 96
    for r in published["strata"]:
        rows = [x for x in published["tasks"] if x["stage"] == r["stage"] and x["model"] == r["model"]]
        delta = []
        for x in rows:
            size = "large" if x["n_train"] > 2000 else "small"
            width = "wide" if x["features"] > 25 else "narrow"
            if r["group"] in (size, width, f"{size}_{width}"):
                delta.append(x["logloss"] - losses[x["stage"], r["reference"], x["task"]])
        assert len(delta) == r["tasks"]
        assert sum(d < -1e-12 for d in delta) == r["wins"]
        assert mean(delta) == pytest.approx(r["delta"], abs=1e-11)


@pytest.mark.skipif(not which("node"), reason="Node is optional for the interaction check")
def test_switches_without_browser():
    js = r"""
const assert = require("node:assert/strict");
const html = require("fs").readFileSync(process.argv[1],"utf8");
const fields = {}, stub = {focus(){},getBoundingClientRect(){return {top:10}}};
for (const [,id] of html.matchAll(/ id="([^"]+)"/g))fields[id]={querySelector(){return stub}};
let handler;
const doc = {getElementById(id){return fields[id]},querySelectorAll(){return []},
             addEventListener(event,f){handler=f}};
const code = html.match(/<script>([\s\S]+?)<\/script>/)[1];
new Function("document", code)(doc);
const click = dataset => handler({target:{closest(){return {...stub,dataset}}}});
for (const stage of ["first","ensemble"]) {
  click({stage});
  for (let pair=0;pair<6;pair++) {
    if(pair<5)click({pair:String(pair)});
    else fields.pair.onchange({target:{value:"5"}});
    for (const cell of fields.matrix.innerHTML.matchAll(/data-group="([^"]+)"/g)) {
      click({group:cell[1]});
      for (const value of ["abs","asc","desc","name","size"])fields.sort.onchange({target:{value}});
      const task = fields["by-task"].innerHTML.match(/data-task="([^"]+)"/)[1];
      click({task});
      assert(fields["by-task"].innerHTML.includes("88011"));
      assert(!/(?:NaN|undefined|null)/.test(Object.values(fields).map(f=>f.innerHTML).join("")));
      click({task});
      assert(!fields["by-task"].innerHTML.includes("88011"));
    }
  }
}
fields.reset.onclick();
assert.equal(fields["by-task"].innerHTML.match(/data-task=/g).length,30);
"""
    subprocess.run([which("node"), "-e", js, str(report.ROOT / report.REPORT)], check=True)
