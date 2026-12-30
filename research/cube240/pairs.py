"""An autonomous four-bit Shapley calculator with exact enumeration of all references."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.official233.report import STYLE


def render():
    return ("""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pairing reference rows · BoostPaths 240</title><style>"""+STYLE+"""
.bits{display:flex;align-items:center;gap:8px;margin:12px 0}
.bits>b{width:128px}
button,.digit{font:600 19px/36px 'Segoe UI',sans-serif;min-width:52px;text-align:center;border-radius:4px;
color:white;background:var(--teal);border:1px solid var(--teal);height:40px;padding:0}
button{cursor:pointer}button:focus-visible,select:focus-visible{outline:3px solid var(--rust);outline-offset:3px}
.same{color:var(--teal);background:#d9efe8}
#x button{background:var(--ink);border-color:var(--ink);color:white}
#x button[aria-pressed=false]{background:white;color:var(--ink)}
select{font:inherit;color:var(--ink);padding:4px;max-width:100%}input{accent-color:var(--teal)}
.bar{height:13px;border-radius:2px;background:#d8e5e3;margin:6px 0 15px}
.bar>div{height:100%;background:var(--teal)}#ind{background:var(--rust)}
.val{float:right;font-weight:bold}.muted{color:var(--muted)}
@media(max-width:500px){.bits{gap:5px}.bits>b{width:100px;font-size:14px}button,.digit{min-width:40px}
th,td{font-size:11.5px;padding:7px 4px}label{white-space:normal} .val{font-size:14px}}
</style><body>
<header><span>BOOSTPATHS</span><span>STUDY 240 · EXPLANATIONS</span></header>
<h1>What changes with the reference?</h1>
<p class="intro">Try all 16 target rows on a four-bit model. Every contribution is exact for its
reference. An average over a few rows can still differ from the population explanation.</p>
<label>Score
<select id="rule">
<option value="mixed">Linear term and two interactions</option>
<option value="linear">Additive score</option><option value="pair">Two-bit parity</option>
<option value="triple">Three-bit parity</option><option value="four">Four-bit parity</option>
<option value="hole">One missing correction</option>
<option value="smooth">Smoothed correction</option></select></label>
<p id="equation" class="muted"></p>
<div class="bits" id="x"><b>Target</b></div>
<div class="bits" id="z"><b>Reference</b></div>
<div class="bits" id="flip"><b>Complement</b></div>
<small>Click any target or reference bit to flip it. Dark green marks a difference from the target.
When a bit already matches the target, inserting it changes nothing.</small>
<div class="scroll"><table><thead><tr><th>Game</th><th>Base</th><th>A</th><th>B</th><th>C</th><th>D</th>
<th>Score</th></tr></thead><tbody id="values"></tbody></table></div>
<p id="activity" aria-live="polite"></p>
<h2>Expected error at this target</h2>
<p>Choose an even number of exact games. All 16 backgrounds have the same probability.
The calculation below averages over the reference distribution. Changing the selected
reference above affects only the example.</p>
<label>Games <input type="range" min="2" max="40" step="2" value="4" id="q">
<output id="count">4</output></label>
<div style="margin-top:20px">Independent rows <span class="val" id="iid"></span></div>
<div class="bar"><div id="ind"></div></div>
<div>Complementary pairs <span class="val" id="anti"></span></div>
<div class="bar"><div id="pair"></div></div>
<p id="reduction"></p>
<details><summary>Derivation and scope</summary>
<p>For a fixed target, one reference gives a contribution vector P with mean U. In a complementary
pair, exactly one reference matches the target at each bit. Each coordinate therefore has a zero
contribution in at least one of the two games. The dot product of their vectors vanishes.</p>
<p>The pair average has second moment E‖P‖²/2. With q/2 independent pairs its squared error
in expectation is (E‖P‖² − 2‖U‖²)/q. With q independent rows it is (E‖P‖² − ‖U‖²)/q.
These expressions concern the contributions, excluding the baseline.</p>
<p>The pointwise reduction requires invariance under complementing every field at once.
This page uses a uniform binary distribution and one player per bit. It is an illustration
separate from the tabular benchmark.</p></details>
<footer>Every reference is evaluated over every coalition. Values are rounded for display.
Nothing leaves your browser.</footer>
<script>
"use strict";
const el=id=>document.getElementById(id);
const domain=Array.from({length:16},(_,i)=>i),flags=[8,4,2,1];
const bits=x=>flags.map(i=>Number(Boolean(i&x)));
const signs=x=>bits(x).map(v=>2*v-1);
const sum=x=>x.reduce((s,v)=>s+v,0);
const norm=x=>sum(x.map(v=>v*v));
const mix=(a,b)=>a.map((v,i)=>(v+b[i])/2);
const avg=a=>a[0].map((v,i)=>sum(a.map(t=>t[i]))/a.length);
const sq=(a,b)=>norm(a.map((v,i)=>v-b[i]));
const fmt=v=>Math.abs(v)<.0000005?"0":Number(v.toFixed(5)).toString();
const rules={
 mixed:["Using signs a, b, c, d = 2 × bit − 1, the score is a + b c − a c d.",(a,b,c,d)=>a+b*c-a*c*d],
 linear:["The score is 3A − B + C − 2D with bits coded 0 or 1.",(a,b,c,d)=>.5*(3*a-b+c-2*d+1)],
 pair:["The score is (2A − 1)(2B − 1).",(a,b)=>a*b],
 triple:["The score is (2A − 1)(2B − 1)(2C − 1).",(a,b,c)=>a*b*c],
 four:["The score is the product of all four signs.",(a,b,c,d)=>a*b*c*d],
 hole:["The score vanishes at 0000. Every other address scores 1.",(...z)=>Number(sum(z)>-4)],
 smooth:["The score is 0 at 0000, 0.8 on its four neighbors and 1 elsewhere.",
         (...z)=>sum(z)==-4?0:sum(z)==-2 ? .8 : 1]
};
let x=11,z=6;
function contribution(f,x,z){
 return flags.map(i=>{
   let total=0;
   for(const mask of domain)if(!(mask&i)){
     const a=(x&mask)|(z&~mask);
     const b=(a&~i)|(x&i);
     total+=(f[b]-f[a])/[4,12,12,4][sum(bits(mask))];
   }
   return total;
 });
}
function compute(name,x,z,q){
 const f=domain.map(v=>rules[name][1](...signs(v)));
 const ph=domain.map(t=>contribution(f,x,t)),pop=avg(ph);
 const paired=domain.map(t=>mix(ph[t],ph[15-t]));
 const iid=sum(ph.map(v=>sq(v,pop)))/(16*q);
 const anti=2*sum(paired.map(v=>sq(v,pop)))/(16*q);
 return {f,ph,pop,paired,iid,anti,gain:norm(pop)/q};
}
function update(){
 const q=Number(el("q").value),rule=el("rule").value;
 const {f,ph,pop,paired,iid,anti,gain}=compute(rule,x,z,q);
 el("equation").textContent=rules[rule][0];
 for(const [id,v] of [["x",x],["z",z],["flip",15-z]]){
   const list=el(id).children;
   bits(v).forEach((value,i)=>{
     let node=list[i+1];
     node.textContent=value;
     node.classList.toggle("same",id!=="x"&&value===bits(x)[i]);
     if(id!=="flip")node.setAttribute("aria-pressed",Boolean(value));
   });
 }
 el("values").textContent="";
 for(const [label,b,phi] of [["Reference",f[z],ph[z]],["Complement",f[15-z],ph[15-z]],
    ["Pair mean",(f[z]+f[15-z])/2,paired[z]],["Population",sum(f)/16,pop]]){
   const tr=document.createElement("tr");
   const head=document.createElement("th");head.scope="row";head.textContent=label;tr.append(head);
   for(const a of [b,...phi,b+sum(phi)]){
     const td=document.createElement("td");td.textContent=fmt(a);tr.append(td);
   }
   el("values").append(tr);
 }
 el("activity").textContent="For this pair the squared distance to the population contributions is "+fmt(sq(paired[z],pop))+".";
 el("count").textContent=q;
 el("iid").textContent=fmt(iid);el("anti").textContent=fmt(anti);
 el("ind").style.width=iid>1e-14?"100%":"0";
 el("pair").style.width=iid>1e-14?100*anti/iid+"%":"0";
 el("reduction").textContent="Mean squared error falls by "+fmt(gain)+
  ". This equals the squared norm of the population contributions divided by "+q+".";
}
for(const id of ["x","z","flip"])flags.forEach((value,i)=>{
 const b=document.createElement(id==="flip"?"span":"button");
 b.setAttribute("aria-label",id+" "+"ABCD"[i]);
 if(id==="flip")b.className="digit";
 else b.onclick=()=>{if(id==="x")x^=value;else z^=value;update()};
 el(id).append(b);
});
el("rule").onchange=update;el("q").oninput=update;update();
</script></body></html>
""").encode("utf-8")


if __name__=="__main__":
    path = ROOT/"results/240/References.html"
    if sys.argv[1:]==["--write"] and not path.exists():
        path.write_bytes(render())
    if sys.argv[1:] not in ([],["--write"]) or path.read_bytes()!=render():
        raise SystemExit("240 reference display mismatch")
