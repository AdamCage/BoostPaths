"""Rebuild the self-contained Fork.html from study 171. No network access.

python -m research.depth171.demo                  # write after Python checks
python -m research.depth171.demo --check          # verify an existing copy
python -m research.depth171.demo --check --js     # also exhaustively test the JS with Node
"""
import argparse
import csv
from hashlib import sha256
import json
from math import comb
import subprocess
from unittest.mock import patch

from research.depth171 import run
import numpy as np
from scipy.special import expit

OUT = run.OUT/"Fork.html"
MODES = ("two", "one")


def _selected():
    # This rule depends only on the randomized role and proposal dictionaries.
    for seed in run.SEEDS:
        grid, roles, p, y = run.design(seed)
        tests = run.dictionary(np.arange(5), np.full(5, 4), [seed, 0, 165], "surface")[0]
        pairs = {tuple(t[1:3]) for t in tests if t[0] == 2}
        if all(tuple(sorted(t)) in pairs for t in (roles[1:3], roles[3:])):
            return seed, grid, roles, p, y
    raise ValueError("No complete proposal dictionary")


def _learn(seed, grid, roles, p, y, mode, old):
    # Observe the actual table built by the frozen learn() in this process only.
    made = []
    cls = run.ForkTable

    def observe(*args):
        made.append(cls(*args))
        return made[-1]

    with patch.object(run, "ForkTable", observe):
        result = run.learn(seed, grid, p, y, roles, mode)
    if result != old or len(made) != 1 or old["covered"] != 2:
        raise ValueError("Changed fit or prediction digest")
    t = made[0]
    if t.fanout.tolist() != [8, 8] or not np.isin(t.nodes[:, 0], [0, 2]).all():
        raise ValueError("Expected this repeat's grid and idle nodes")
    nodes = [dict(pair=row[1:3].tolist(), routes=route[:16].tolist()) if row[0] else None
             for row, route in zip(t.nodes, t.routes, strict=True)]
    return t, dict(nodes=nodes, leaves=t.values.tolist(), fields=t.fields.tolist(),
                   risk=result["logloss"], raw=result["raw"])


def _check_routes(tree, payload, grid):
    # The quantile coordinates 2,6,10,14 reduce to 0,1,2,3 in a grid test.
    def branch(node, x):
        if node is None:
            return 0
        a, b = node["pair"]
        return node["routes"][4*int(x[a])+int(x[b])]

    indices = []
    for row in grid.T:
        parent = branch(payload["nodes"][0], row)
        indices.append(8*parent+branch(payload["nodes"][1+parent], row))
    np.testing.assert_array_equal(indices, tree.indices(grid))
    raw = np.take(payload["leaves"], indices)
    np.testing.assert_array_equal(raw, tree.predict(grid, np.full(5, 4)))
    if run.source.digest(raw) != payload["raw"]:
        raise ValueError("Printed node maps cannot recover the archived predictions")
    # Independent 32-coalition game over all five columns, including dummy columns.
    factors = 4**np.arange(5)
    masks = (np.arange(32)[:, None] >> np.arange(5)) & 1
    for ref in (0, 341, 1023, 340, 769):
        anchor = grid[:, ref]
        ids = np.where(masks[:, :, None], grid[None, :, :], anchor[None, :, None])
        game = raw[np.einsum("mij,i->mj", ids, factors)]
        phi = np.zeros((1024, 5))
        tree.contribute(phi, grid, anchor, np.arange(5))
        for j in range(5):
            expected = sum((game[k | 1 << j]-game[k])/(5*comb(4, k.bit_count()))
                           for k in range(32) if not k & (1 << j))
            np.testing.assert_allclose(phi[:, j], expected, atol=1e-14, rtol=0.)
        np.testing.assert_allclose(raw[ref]+phi.sum(1), raw, atol=1e-14, rtol=0.)


def build():
    protocol = json.loads((run.OUT/"protocol.json").read_bytes())
    records = list(map(json.loads, (run.OUT/"runs.jsonl").read_bytes().splitlines()))
    if run.signature() != protocol or [r["seed"] for r in records] != protocol["seeds"]:
        raise ValueError("Changed experiment 171")
    seed, grid, roles, p, y = _selected()
    old = next(r for r in records if r["seed"] == seed)
    first = records[0]["results"]
    if (seed != 171002 or roles.tolist() != [2, 0, 4, 1, 3] or len(records) != 256
            or first["two"]["covered"] != 0 or first["one"]["raw"] != first["two"]["raw"]
            or run.source.digest(roles, p, y) != old["data"] or run.bound(p) != old["floor"]
            or run.entropy(p).mean() != old["bayes"]):
        raise ValueError("Changed example or data hash")
    with (run.OUT/"means.csv").open(encoding="utf-8-sig", newline="") as src:
        summary = {r["mode"]: r for r in csv.DictReader(src)}
    data = dict(seed=seed, roles=roles.tolist(), floor=old["floor"], bayes=old["bayes"], data=old["data"],
                coverage=sum(r["results"]["two"]["covered"] == 2 for r in records))
    trees = {}
    for mode in MODES:
        trees[mode], entry = _learn(seed, grid, roles, p, y, mode, old["results"][mode])
        _check_routes(trees[mode], entry, grid)
        losses = np.asarray([r["results"][mode]["logloss"] for r in records])
        below = sum(r["results"][mode]["logloss"] < r["floor"]-1e-10 for r in records)
        if (abs(losses.mean()-float(summary[mode]["logloss"])) > 1e-12
                or int(summary[mode]["below"]) != below):
            raise ValueError("Inconsistent aggregate")
        data[mode] = dict(**entry, mean=float(losses.mean()), below=below)
    print(f"Seed {seed}, 1,024 rows, two archive matches and exact five-column coalition checks.")
    return data, trees, grid, p


ENGINE = r"""
const cube = i => [0,1,2,3,4].map(j=>(i >> (2*j)) & 3);
const ordinal = row => row.reduce((z,x,j)=>z+(x << (2*j)),0);
const U = x => x===0 || x===3 ? 1 : -1;
const prob = f => 1/(1+Math.exp(-f));
function truth(x) {
  const [s,a,b,c,d]=D.roles, sign=U(x[s]);
  const pair=sign<0 ? [a,b] : [c,d], product=U(x[pair[0]])*U(x[pair[1]]);
  return {p:.5+.18*sign+.24*product,sign,pair,product};
}
function branch(node,x) {
  if (!node) return 0;
  const [a,b]=node.pair;
  return node.routes[4*x[a]+x[b]];
}
function path(model,x) {
  const root=model.nodes[0], parent=branch(root,x), child=model.nodes[parent+1];
  const side=branch(child,x), index=8*parent+side;
  return {root,parent,child,side,index,raw:model.leaves[index]};
}
// Only 1,024 possible raw inputs. Compute all leaves locally from the stored maps.
const rows=Array.from({length:1024},(_,i)=>cube(i));
const binomial=[[1],[1,1],[1,2,1],[1,3,3,1],[1,4,6,4,1]];
function prepare(model) {
  const m=model.fields.length;
  model.logits=Float64Array.from(rows,x=>path(model,x).raw);
  model.masks=new Int32Array(1<<m);
  model.weight=new Float64Array(1<<m);
  for (let mask=0;mask<(1<<m)-1;mask++) {
    let active=0, bits=0;
    for (let j=0;j<m;j++) if (mask & (1<<j)) { active++; bits|=3<<(2*model.fields[j]); }
    model.masks[mask]=bits;
    model.weight[mask]=1/(m*binomial[m-1][active]);
  }
  model.masks[(1<<m)-1]=model.fields.reduce((mask,j)=>mask|(3<<(2*j)),0);
}
prepare(D.two); prepare(D.one);
function explain(model,x,r) {
  const obs=ordinal(x), ref=ordinal(r), v=model.logits, game=new Float64Array(model.masks.length);
  for (let k=0;k<game.length;k++) {
    const mask=model.masks[k];
    game[k]=v[(obs & mask) | (ref & ~mask)];
  }
  const phi=new Float64Array(5);
  for (let j=0;j<model.fields.length;j++) {
    const bit=1<<j;
    let delta=0;
    for (let k=0;k<game.length;k++) if (!(k & bit)) delta+=model.weight[k]*(game[k|bit]-game[k]);
    phi[model.fields[j]]=delta;
  }
  return {base:v[ref],phi,raw:v[obs]};
}
"""

NODE_CHECK = r"""
const {createHash}=require("node:crypto");
const results={truth:rows.map(x=>truth(x).p)};
for (const mode of ["two","one"]) {
  const m=D[mode], h=createHash("sha256"), a=new Float64Array(1024*5);
  for (const ref of rows) {
    for (let i=0;i<1024;i++) {
      const {phi,base,raw}=explain(m,rows[i],ref);
      if (Math.abs(base+phi.reduce((a,b)=>a+b,0)-raw)>1e-14) throw Error("Efficiency");
      a.set(phi,5*i);
    }
    h.update(Buffer.from(a.buffer));
  }
  results[mode]={digest:h.digest("hex"),leaves:rows.map(x=>path(m,x).index),
                 logits:Array.from(m.logits),prob:Array.from(m.logits,prob)};
}
process.stdout.write(JSON.stringify(results));
"""


def check_js(engine, trees, grid, p):
    js = subprocess.run(["node", "-"], input=engine+NODE_CHECK, text=True, encoding="utf-8",
                        stdout=subprocess.PIPE, check=True)
    values = json.loads(js.stdout)
    np.testing.assert_array_equal(values["truth"], p)
    for mode, t in trees.items():
        info = values[mode]
        raw = t.predict(grid, np.full(5, 4))
        np.testing.assert_array_equal(info["leaves"], t.indices(grid))
        np.testing.assert_array_equal(info["logits"], raw)
        np.testing.assert_allclose(info["prob"], expit(raw), atol=3e-16, rtol=0.)
        h = sha256()
        for ref in grid.T:
            a = np.zeros((1024, 5))
            t.contribute(a, grid, ref, np.arange(5))
            h.update(a.astype("<f8", copy=False).tobytes())
        if h.hexdigest() != info["digest"]:
            raise ValueError("Changed JS Shapley results")
        print(f"{mode}: all 1,024 leaves, logits and probabilities, 1,048,576 Shapley vectors matched.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare with the generated page without writing.")
    parser.add_argument("--js", action="store_true", help="Also test all input and reference pairs with Node.")
    args = parser.parse_args()
    data, trees, grid, p = build()
    engine = "const D="+json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))+";\n"+ENGINE
    content = PAGE.replace("/* ENGINE */", engine).replace("/* CONTROLS */", CONTROLS)
    if args.js:
        check_js(engine, trees, grid, p)
    if args.check:
        if content != OUT.read_text(encoding="utf-8"):
            raise ValueError("Stale Fork.html")
    else:
        OUT.write_text(content, encoding="utf-8", newline="\n")
    print(OUT, sha256(content.encode()).hexdigest())


PAGE = r"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>Fork · Как дерево выбирает пару</title>
<style>
*{box-sizing:border-box}
:root{--ink:#172e32;--sub:#526768;--rule:#d8e0de;--dark:#133b38;--accent:#007464;--pos:#007868;--neg:#bc542b;--paper:#f4f6f3}
body{margin:0;color:var(--ink);font:15px/1.48 "Segoe UI",system-ui,sans-serif;background:var(--paper);font-variant-numeric:tabular-nums}
main,header,footer{width:min(1152px,94%);margin:auto}
button,summary,a{font:inherit;cursor:pointer;color:inherit}
button{border:0;background:transparent;padding:0;touch-action:manipulation}
button:focus-visible,summary:focus-visible,a:focus-visible{outline:3px solid #e48d32;outline-offset:3px}
button:disabled{opacity:.42;cursor:default}
button:not(:disabled):hover{filter:brightness(.93)}
button:active{transform:translateY(1px)}
h1,h2,h3,p,figure{margin:0}
h1{font-size:clamp(28px,3.8vw,45px);line-height:1.13;letter-spacing:-.043em;font-weight:690}
h2{font-size:20px;letter-spacing:-.025em;line-height:1.2}
h3{font-size:16px;line-height:1.27}
small,.muted{color:var(--sub)}
small{font-size:13px}
header,.top,.line,.brand,.actions,.legend,.routeEnd,.bottom{display:flex;align-items:center}
header,.top,.line,.bottom{justify-content:space-between;gap:12px}
header{min-height:67px;border-bottom:1px solid var(--rule)}
.brand{gap:9px;font-size:23px;font-weight:750;letter-spacing:-.9px}
.brand svg{border-radius:11px;background:var(--dark)}
.brand span{margin-left:9px;padding-left:17px;border-left:1px solid #c9d4cf;color:var(--sub);font-size:13px;font-weight:500;letter-spacing:.01em}
header a{color:var(--accent);font-weight:600;text-decoration:none;font-size:14px}
.top{padding:25px 0 21px;align-items:end}
.top p{margin-top:8px;color:var(--sub);font-size:16px}
.actions{gap:8px;flex-shrink:0}
.action{display:inline-flex;gap:7px;align-items:center;background:white;padding:9px 13px;border:1px solid #cdd9d4;border-radius:10px;font-weight:600;font-size:14px}
.action.primary{background:var(--dark);color:white;border-color:var(--dark)}
.box{background:#fff;border:1px solid var(--rule);border-radius:19px;box-shadow:0 2px 6px #163a301f}
.controls{display:grid;grid-template-columns:2.55fr 1fr;overflow:hidden}
.inputs{padding:18px 22px 16px}
.tabs{display:flex;background:#ebf0ec;padding:3px;border-radius:10px}
.tabs button{padding:6px 15px;border-radius:8px;font-size:14px;font-weight:600;color:#586969}
.tabs button[aria-pressed=true]{color:var(--dark);background:white;box-shadow:0 1px 3px #152f2730}
.link{font-weight:600;font-size:13px;color:var(--accent)}
.link:hover,header a:hover{text-decoration:underline}
.fields{display:grid;gap:16px;grid-template-columns:repeat(5,minmax(0,1fr));margin:15px 0}
.field{min-width:0}
.field b{font-size:17px;line-height:1.1}
.field small{font-size:12px}
.options{display:flex;gap:3px;margin-top:8px}
.options button{flex:1;background:#eff3f0;color:#3e5653;border-radius:7px;padding:7px 0;font-weight:600}
.options [aria-pressed=true]{background:var(--dark);color:white}
.options button:hover{box-shadow:inset 0 0 0 2px #638981}
.inputs .bottom{font-size:13px;color:var(--sub)}
.inputs .bottom button{margin-left:auto}
.truth{position:relative;display:flex;flex-direction:column;justify-content:center;align-items:start;gap:4px;padding:20px 24px;color:#fff;background:var(--dark);isolation:isolate}
.truth::after{content:"";position:absolute;inset:0;z-index:-1;background:radial-gradient(#9ed8bb55 1px,transparent 1px) 0 0/13px 13px;mask-image:linear-gradient(100deg,transparent 49%,#000)}
.truth strong{color:#c3ef97;font-size:42px;font-weight:620;letter-spacing:-.042em;line-height:1.12}
.truth p{font-size:14px}
.truth small{color:#d8e9df}
.truth .lab{color:#cfe6dc;font-size:14px;font-weight:600}
.models{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px;margin:17px 0}
.model{--tone:#007665;--light:#e4f4ed;--border:#b2d8ca;overflow:hidden;padding:18px 21px 14px}
.model.one{--tone:#3f58a0;--light:#edf1fc;--border:#c5cfed}
.model h2{color:var(--tone)}
.model .name{display:inline-flex;gap:6px;align-items:center;color:var(--tone);font-size:11px;font-weight:700;letter-spacing:1.4px;text-transform:uppercase}
.model .name::before{content:"";display:inline-block;width:8px;height:8px;border-radius:50%;background:currentColor}
.model .rate{text-align:right;white-space:nowrap;line-height:1.12}
.rate strong{display:block;color:var(--tone);font-weight:650;font-size:34px;letter-spacing:-.04em}
.rate small{font-size:12px}
.calc{display:flex;align-items:center;justify-content:space-between;border-top:1px solid var(--rule);padding-top:12px;color:var(--sub);font-size:13px}
.calc b{font-weight:600;color:var(--ink)}
.diagram{position:relative;margin:14px 0 5px;height:167px;background:#f8faf8;border:1px solid #e4eae6;border-radius:14px;overflow:hidden}
.diagram svg{width:100%;height:100%;display:block}
.root,.routeEnd{position:absolute;left:50%;transform:translateX(-50%);white-space:nowrap;font-size:14px;border:1px solid var(--border);font-weight:600;line-height:1.3}
.root{top:8px;padding:4px 15px;border-radius:8px;color:var(--tone);background:var(--light)}
.routeEnd{bottom:9px;border-radius:8px;background:white;overflow:hidden}
.routeEnd span,.routeEnd b{padding:5px 11px}
.routeEnd span{color:var(--tone)}
.routeEnd b{color:#fff;background:var(--tone)}
.branches{position:absolute;top:58px;left:0;right:0;display:grid;grid-template-columns:repeat(8,1fr)}
.branches button{display:grid;justify-items:center;gap:1px;color:#667776;line-height:1.4}
.branches strong{display:grid;place-items:center;height:26px;width:26px;border:1px solid #bac9c6;border-radius:50%;background:white;font-weight:600;font-size:13px}
.branches button:hover strong{border-color:var(--tone)}
.branches button[aria-pressed=true] strong{background:var(--tone);border-color:var(--tone);color:white;box-shadow:0 0 0 4px var(--light)}
.branches button span{font-size:12px;background:#f8faf8;padding:0 2px}
.branches button[aria-pressed=true] span{font-weight:700;color:var(--tone)}
.diagramNote{font-size:12px;color:var(--sub);line-height:1.5;margin:7px 0 12px}
.mapblock{margin-top:12px;padding-top:10px;border-top:1px solid var(--rule)}
summary{list-style:none;color:var(--tone,var(--accent));font-weight:600;font-size:14px;display:flex;align-items:center;justify-content:space-between}
summary::-webkit-details-marker{display:none}
summary::after{content:"+";font-size:20px;font-weight:450;line-height:1}
details[open] summary::after{content:"−"}
.maps{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-top:12px}
.maps h3{font-size:14px}
.maps p{font-size:13px;color:var(--sub);margin-top:5px}
.mapgrid{display:grid;grid-template-columns:25px repeat(4,1fr);gap:3px;margin:7px 0}
.mapgrid button,.mapgrid span{text-align:center;border-radius:4px;font-size:13px;line-height:25px}
.mapgrid button{background:var(--light);color:var(--tone)}
.mapgrid button[aria-pressed=true]{background:var(--tone);color:white;font-weight:700}
.mapgrid span{color:var(--sub);font-weight:650}
.shap{margin-top:12px}
.barrow{display:grid;grid-template-columns:30px 1fr 75px;align-items:center;gap:9px;font-size:13px;min-height:24px}
.barrow>span:first-child{font-weight:650}
.track{background:#f4f6f4;border-radius:3px;height:10px;position:relative}
.track::after{content:"";position:absolute;left:50%;top:-2px;bottom:-2px;width:1px;background:#98aaa9}
.track i{display:block;position:absolute;top:0;bottom:0;border-radius:3px;transition:width .18s,left .18s}
.number{text-align:right;font-size:14px;font-weight:600}
.legend{font-size:12px;gap:10px;color:var(--sub)}
.legend i{display:inline-block;width:8px;height:8px;border-radius:2px;margin-right:4px}
.formula{font-size:13px;background:#f5f7f5;border-radius:8px;padding:8px 10px;margin-top:8px;color:#435b58;display:flex;gap:8px;align-items:center;justify-content:space-between}
.formula b{font-weight:650;white-space:nowrap}
.formula .equation{text-align:right;font-size:14px}
.help{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin:18px 2px 23px}
.help p,.about p{font-size:14px;color:var(--sub);margin-top:6px}
.about{padding:23px;scroll-margin-top:15px}
.aboutGrid{display:grid;grid-template-columns:1.13fr 1fr;gap:28px;margin-top:14px}
table{width:100%;border-collapse:collapse;font-size:14px}
th,td{padding:7px 5px;text-align:right;border-bottom:1px solid var(--rule)}
th{color:var(--sub);font-size:12px}
td:first-child,th:first-child{text-align:left}
td:nth-child(3){font-weight:650}
.hash{overflow-wrap:anywhere;font-size:12px;color:var(--sub);margin-top:8px}
.hash code{display:block;margin:4px 0 10px;color:var(--ink)}
footer{display:flex;justify-content:space-between;color:var(--sub);font-size:12px;padding:18px 0 30px}
@media(max-width:970px){
  .fields{gap:10px}
  .inputs{padding:16px}
  .truth{padding:17px}
  .truth strong{font-size:37px}
  .controls{grid-template-columns:2.6fr 1fr}
  .model{padding:15px}
  .formula{display:block}
  .formula .equation{display:block;text-align:left}
  .top{align-items:flex-start;flex-direction:column}
  .maps{gap:12px}
  .rate strong{font-size:30px}
}
@media(max-width:800px){
  main,header,footer{width:min(94%,630px)}
  .controls,.models,.help,.aboutGrid{grid-template-columns:1fr}
  .truth{display:grid;grid-template-columns:1fr auto;gap:3px 10px;align-items:center;justify-content:stretch}
  .truth .lab{grid-column:1;grid-row:1}
  .truth strong{grid-column:2;grid-row:1/4}
  .truth p,.truth small{grid-column:1}
  .formula{display:flex}
  .help{margin:20px 5px;gap:15px}
  .aboutGrid{gap:18px}
  .fields{grid-template-columns:repeat(3,minmax(0,1fr));gap:10px 15px}
  .options button{min-width:0;padding:8px 0}
}
@media(max-width:485px){
  .brand span{font-size:11px;max-width:110px;padding-left:10px;margin-left:0}
  .brand{font-size:20px}
  header a{font-size:12px}
  .top{padding:18px 0}
  .top p{font-size:14px}
  .fields{grid-template-columns:repeat(2,minmax(0,1fr))}
  .inputs .line,.bottom{flex-wrap:wrap}
  .inputs .bottom button{margin-left:0}
  .bottom{gap:5px}
  .tabs button{padding:6px 11px}
  .truth strong{font-size:30px}
  .truth small,.truth p{font-size:12px}
  .model,.inputs,.about{padding:13px}
  .model h2{font-size:18px}
  .rate small{font-size:11px}
  .rate strong{font-size:27px}
  .formula{display:block}
  .shap h3{font-size:15px}
  .legend{font-size:11px;gap:5px}
  .calc{font-size:12px}
  .branches button span{font-size:11px}
  .actions{gap:6px}
  .action{padding:8px 10px;font-size:13px}
  .maps{grid-template-columns:1fr}
  .maps section{max-width:275px}
}
@media(prefers-reduced-motion:reduce){*{transition:none!important}}
</style>
</head>
<body>
<header>
 <div class="brand"><svg width="35" height="35" viewBox="0 0 35 35" aria-hidden="true"><path d="M17.5 8v6L9 22v5m8.5-13L26 22v5" fill="none" stroke="#beec95" stroke-width="2.4"/><g fill="#beec95"><circle cx="17.5" cy="8" r="3.5"/><circle cx="9" cy="26" r="3.5"/><circle cx="26" cy="26" r="3.5"/></g></svg>Fork<span>171 · Синтетический опыт</span></div>
 <a href="#about">О границе риска ↓</a>
</header>
<main>
 <div class="top">
  <div><h1>Как дерево выбирает пару</h1>
   <p>Меняйте пять полей и следите, какой путь пройдут два обученных дерева.</p></div>
  <div class="actions"><button type="button" class="action" id="reset">Сбросить</button>
   <button type="button" class="action primary" id="other">Другой объект <span aria-hidden="true">↗</span></button></div>
 </div>
 <section class="controls box" aria-label="Объект и опора">
  <div class="inputs">
   <div class="line"><div class="tabs" role="group" aria-label="Что меняем">
    <button id="obs" type="button" aria-pressed="true">Объект</button>
    <button id="ref" type="button" aria-pressed="false">Опора</button>
   </div><button class="link" id="copy" type="button">Сделать объект опорой</button></div>
   <div class="fields" id="fields"></div>
   <div class="bottom"><span id="additional"></span><button class="link" type="button" id="example">Пример со сменой X₄ →</button></div>
  </div>
  <div class="truth" aria-live="polite">
   <span class="lab">Истинная вероятность</span><strong id="truth"></strong>
   <p id="logic"></p><small id="law"></small>
  </div>
 </section>
 <div class="models" id="models"></div>
 <section class="help">
  <div><h3>Как прочитать развилку</h3>
   <p>Корень видит X₂ и X₃. В ветвях 0–3 оба дерева проверяют X₁ и X₅. В ветвях 4–7 первое дерево переключается на X₂ и X₄. Второе сохраняет X₁ и X₅ или пропускает проверку. Попробуйте пример с изменением X₄. У второго дерева прогноз останется прежним.</p></div>
  <div><h3>Что объясняют полосы</h3>
   <p>Вклады Шепли показывают изменение логита при переходе от опоры к объекту. Учитываются все сочетания полей. Даже поле за пределами видимого пути может влиять на другие маршруты. Смена опоры меняет вклады, а логит F объекта и прогноз 1 / (1 + exp(−F)) сохраняются.</p></div>
 </section>
 <section class="box about" id="about">
  <h2>Что доказывает этот опыт</h2>
  <div class="aboutGrid">
   <div>
    <h3>Граница для общего условия</h3>
    <p>Пять исходных полей независимы и равномерны на уровнях 0, 1, 2, 3. Знак U равен +1 для 0 и 3, −1 для 1 и 2. В показанном повторе S = U(X₃). Если S = −1, берём P = U(X₁)·U(X₅), иначе P = U(X₂)·U(X₄). Вероятность класса 1 равна 0,5 + 0,18 S + 0,24 P.</p>
    <p>В фиксированном словаре одно условие несёт информацию о знаках U максимум двух полей. Даже проверка старших битов четырёх столбцов не сообщает их знаки U. Два общих условия, по одному на каждый уровень, оставляют хотя бы один знак неизвестным. Персональные карты выходов в родительских узлах это ограничение сохраняют.</p>
    <p>Отсюда нижняя граница средней Log Loss <b id="bound"></b> при одном общем условии на каждом из двух уровней. Это минимум риска при исключении одного знака. Для того же словаря и фиксированных кодов ограничение действует на одно дерево. Ансамбли, другая глубина и произвольная смена кодировки выходят за пределы утверждения.</p>
   </div>
   <div>
    <h3>Риск по всем 1 024 входам</h3>
    <p>Меньшая Log Loss лучше. Условные вероятности известны. Для обучения на каждом входе сгенерированы восемь независимых меток.</p>
    <table><thead><tr><th>Правило</th><th>Повтор<br>171002</th><th>Среднее<br>за 256</th><th>Ниже<br>границы</th></tr></thead><tbody id="results"></tbody></table>
    <p id="scope"></p>
    <p>В первом повторе 171001 в словарь не попала ни одна из двух нужных пар, прогнозы деревьев совпали. Здесь показан первый по номеру повтор, где обе пары доступны. Правило выбора использует состав словаря до обучения. На втором уровне допускаются до двух разных условий у <b>two</b> и до одного у <b>one</b>. Корень обеих моделей выбран обучением.</p>
   </div>
  </div>
  <details class="mapblock"><summary>Воспроизводимость и контрольные суммы</summary>
   <p>Источник — локальный архив исследования 171. Логиты двух обученных деревьев сверены с архивом по всем входам. Исходные поля, листья и карты ветвления встроены в страницу. Для полной проверки кода JavaScript с Node.js выполните <code>python -m research.depth171.demo --check --js</code>. Проверяются все 1 048 576 пар объекта и опоры для каждого дерева.</p>
   <div id="hashes" class="hash"></div>
  </details>
 </section>
 <noscript>Для интерактивного опыта включите JavaScript в браузере.</noscript>
</main>
<footer><span>Fork · Исследование 171</span><span>Работает без сети</span></footer>
<script>
/* ENGINE */
/* CONTROLS */
</script>
</body>
</html>
"""


CONTROLS = r"""
const $ = id=>document.getElementById(id);
const range = n=>Array.from({length:n},(_,i)=>i);
const field = i=>'X'+'₁₂₃₄₅'[i];
const pair = a=>a.map(field).join(' и ');
const short = n=>n?n.pair.map(field).join(''):'—';
const decimal = (n,k=3)=>n.toFixed(k).replace('.',',').replace('-','−');
const signed = (n,k=3)=>Math.abs(n)<.5*10**(-k)?decimal(0,k):(n>0?'+':'')+decimal(n,k);
const percent = n=>decimal(100*n,1)+' %';
const pressed = (b,flag)=>b.setAttribute('aria-pressed',String(flag));
const initial=[1,0,0,0,3], anchor=[0,1,1,1,1];
let x=initial.slice(), ref=anchor.slice(), editingRef=false;
const modes=['two','one'];
const fields=range(5), digits=range(4), branches=range(8);
$('fields').innerHTML=fields.map(j=>`
 <div class="field"><div class="line"><b>${field(j)}</b><small id="sign${j}"></small></div>
 <div class="options" role="group" aria-label="Значение поля ${j+1}">${digits.map(v=>
 `<button type="button" id="f${j}-${v}" data-field="${j}" data-value="${v}">${v}</button>`).join('')}</div></div>`).join('');
function card(mode) {
 const model=D[mode];
 return `<section class="model box ${mode}" aria-label="Дерево ${mode}">
  <div class="line">
   <div><span class="name">${mode}</span><h2>${mode==='two'?'Два условия на выбор':'Одно общее условие'}</h2></div>
   <div class="rate" aria-live="polite"><strong id="${mode}rate"></strong><small id="${mode}diff"></small></div>
  </div>
  <figure class="diagram" aria-label="Путь объекта через два уровня">
   <svg viewBox="0 0 400 165" preserveAspectRatio="none" aria-hidden="true" id="${mode}graph"></svg>
   <div class="root" id="${mode}root"></div>
   <div class="branches" role="group" aria-label="Номер ветви и проверяемые поля">
    ${branches.map(i=>`<button type="button" data-branch="${i}" id="${mode}b${i}" data-mode="${mode}"
     aria-label="Перейти в ветвь ${i}, ${model.nodes[i+1]?pair(model.nodes[i+1].pair):'пропуск проверки'}">
     <strong>${i}</strong><span>${short(model.nodes[i+1])}</span></button>`).join('')}
   </div>
   <div class="routeEnd" id="${mode}end"></div>
  </figure>
  <p class="diagramNote">Нажмите на номер ветви, чтобы подобрать значения в корне.</p>
  <div class="calc"><span id="${mode}trace"></span><b id="${mode}raw"></b></div>
  <div class="shap">
   <div class="line"><h3>Вклады Шепли</h3><div class="legend"><span><i style="background:var(--neg)"></i>Снижают</span><span><i style="background:var(--pos)"></i>Повышают</span></div></div>
   <div style="height:5px"></div>
   ${fields.map(j=>`<div class="barrow"><span>${field(j)}</span><div class="track"><i id="${mode}bar${j}"></i></div><b class="number" id="${mode}v${j}"></b></div>`).join('')}
   <div class="formula"><span>Опора + сумма вкладов</span><b class="equation" id="${mode}eq"></b></div>
  </div>
  <details class="mapblock"><summary>Карты двух узлов</summary>
    <div class="maps"><section id="${mode}map0"></section><section id="${mode}map1"></section></div>
    <small>Число в ячейке — номер выхода. Нажмите на ячейку, чтобы задать два значения объекта. Ветвь может измениться.</small>
  </details>
 </section>`;
}
$('models').innerHTML=modes.map(card).join('');
function mapTable(node,label) {
 if (!node) return '<h3>Второй уровень</h3><p>Проверка пропущена. Из этой ветви дерево всегда идёт на выход 0.</p>';
 const [a,b]=node.pair;
 return `<h3>${label}</h3><p>Строки ${field(a)} · столбцы ${field(b)}</p>
  <div class="mapgrid"><span></span>${digits.map(v=>`<span>${v}</span>`).join('')}
  ${digits.map(u=>`<span>${u}</span>${digits.map(v=>{
   const route=node.routes[u*4+v];
   return `<button type="button" data-cell="${[a,b,u,v].join(',')}" aria-pressed="${x[a]===u&&x[b]===v}"
      aria-label="${field(a)} равно ${u}, ${field(b)} равно ${v}, выход ${route}">${route}</button>`;
  }).join('')}`).join('')}</div>`;
}
function renderCard(mode,pathway,attrs,p,scale) {
 const {root,parent,child,side,index,raw}=pathway, predicted=prob(raw);
 $(mode+'rate').textContent=percent(predicted);
 $(mode+'rate').title='Вероятность класса 1 · '+decimal(predicted,8);
 $(mode+'diff').textContent=signed(100*(predicted-p),1)+' п. п. от истины';
 $(mode+'root').textContent='Корень · '+pair(root.pair);
 const xPos=i=>25+50*i;
 const curve=i=>`M200 32 C200 46 ${xPos(i)} 41 ${xPos(i)} 59`;
 $(mode+'graph').innerHTML=`<g fill="none" stroke="#c9d6d1" stroke-width="1.25">
   ${branches.map(i=>`<path d="${curve(i)}"/>`).join('')}
   <path d="${curve(parent)} M${xPos(parent)} 87 C${xPos(parent)} 121 200 104 200 133" stroke="var(--tone)" stroke-width="2.7"/></g>`;
 branches.forEach(i=>pressed($(mode+'b'+i),i===parent));
 const label=child?pair(child.pair):'Без проверки';
 $(mode+'end').innerHTML=`<span>${label} → ${side}</span><b>Лист ${index}</b>`;
 $(mode+'trace').textContent=`Ветвь ${parent} · выход ${side} · лист ${index}`;
 $(mode+'raw').textContent='Логит '+decimal(raw);
 $(mode+'raw').title=String(raw);
 const {base,phi}=attrs, total=phi.reduce((a,b)=>a+b,0);
 fields.forEach(j=>{
   const v=phi[j], c=v<0?'var(--neg)':v>0?'var(--pos)':'var(--sub)', size=50*Math.abs(v)/scale;
   const bar=$(mode+'bar'+j), num=$(mode+'v'+j);
   bar.style.width=size+'%'; bar.style.left=(v<0?50-size:50)+'%'; bar.style.background=c;
   num.textContent=signed(v); num.style.color=c; num.title=String(v);
 });
 $(mode+'eq').textContent=decimal(base)+(total<0?' − ':' + ')+decimal(Math.abs(total))+' ≈ '+decimal(raw);
 $(mode+'eq').title='Показаны округлённые числа. Погрешность суммы '+Math.abs(base+total-raw).toExponential(2);
 $(mode+'map0').innerHTML=mapTable(root,'Корень');
 $(mode+'map1').innerHTML=mapTable(child,'Ветвь '+parent);
}
function render() {
 const active=editingRef?ref:x;
 pressed($('obs'),!editingRef); pressed($('ref'),editingRef);
 $('copy').disabled=ordinal(x)===ordinal(ref);
 fields.forEach(j=>{
   $('sign'+j).textContent='U '+signed(U(active[j]),0);
   digits.forEach(v=>pressed($('f'+j+'-'+v),v===active[j]));
 });
 $('additional').textContent=(editingRef?'Объект':'Опора')+'  ·  '+(editingRef?x:ref).join('  ·  ');
 $('example').textContent=x[3]===1&&initial.every((v,j)=>j===3||x[j]===v)?'Пример с X₄ = 0 →':'Пример с X₄ = 1 →';
 const t=truth(x);
 $('truth').textContent=percent(t.p);
 $('logic').textContent='S = '+signed(t.sign,0)+'  ·  '+pair(t.pair)+'  ·  P = '+signed(t.product,0);
 $('law').textContent='0,50 '+(t.sign<0?'−':'+')+' 0,18 '+(t.product<0?'−':'+')+' 0,24';
 const vals=modes.map(m=>explain(D[m],x,ref));
 const scale=Math.max(.001,...vals.flatMap(a=>Array.from(a.phi,Math.abs)));
 modes.forEach((mode,i)=>renderCard(mode,path(D[mode],x),vals[i],t.p,scale));
}
function edit(which) { editingRef=which; render(); }
$('fields').addEventListener('click',e=>{
 const b=e.target.closest('button[data-field]'); if(!b) return;
 (editingRef?ref:x)[+b.dataset.field]=+b.dataset.value;
 render();
});
$('obs').onclick=()=>edit(false);
$('ref').onclick=()=>edit(true);
$('copy').onclick=()=>{ref=x.slice();edit(false);};
$('reset').onclick=()=>{x=initial.slice();ref=anchor.slice();edit(false);};
$('other').onclick=()=>{x=cube((ordinal(x)+1+Math.floor(Math.random()*1023))%1024);edit(false);};
$('example').onclick=()=>{
 const prev=x[3]===1&&initial.every((v,j)=>j===3||x[j]===v);
 x=initial.slice(); if(!prev)x[3]=1; edit(false);
};
$('models').addEventListener('click',e=>{
 const b=e.target.closest('button'); if(!b) return;
 if (b.dataset.cell) {
   const parent=b.parentElement.parentElement;
   const [a,c,u,v]=b.dataset.cell.split(',').map(Number);
   x[a]=u; x[c]=v; edit(false);
   const next=parent.querySelector('button[aria-pressed=true]')||parent.closest('details').querySelector('summary');
   next.focus({preventScroll:true});
 } else if (b.dataset.branch!==undefined) {
   const root=D[b.dataset.mode].nodes[0], k=+b.dataset.branch, [a,c]=root.pair;
   let best=Infinity, row=x;
   for (const u of digits) for (const v of digits) {
     const cost=Math.abs(x[a]-u)+Math.abs(x[c]-v);
     if (cost<best && root.routes[4*u+v]===k) {
       row=x.slice(); row[a]=u; row[c]=v; best=cost;
     }
   }
   x=row;edit(false);
 }
});
$('bound').textContent=decimal(D.floor,6);
$('results').innerHTML=modes.map(m=>`<tr><td>${m}</td><td>${decimal(D[m].risk,6)}</td>
  <td>${decimal(D[m].mean,6)}</td><td>${D[m].below} / 256</td></tr>`).join('');
$('scope').textContent='Байесовский риск '+decimal(D.bayes,6)+'. В '+D.coverage+' из 256 повторов обе нужные пары вошли в случайный словарь.';
$('hashes').innerHTML=[['Данные',D.data],['Логиты two',D.two.raw],['Логиты one',D.one.raw]]
 .map(([name,value])=>`${name} · SHA256<code>${value}</code>`).join('');
render();
"""


if __name__ == "__main__":
    main()
