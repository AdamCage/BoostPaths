"""Build or verify the self-contained MOT explorer for RelayBoost (study 246)."""
import argparse
import json
from math import isfinite
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


OUTPUT = Path(__file__).resolve().parents[2] / "results" / "246" / "Relay.html"


def _payload(data):
    """Only embed the numerical predictor and the two synthetic inputs."""
    def number(x):
        return type(x) in (int, float) and isfinite(x)

    def vector(v, n):
        return len(v) == n and all(number(x) for x in v)

    def split(j, t):
        return type(j) is int and type(t) is int and 0 <= j < 6 and 0 <= t < len(cuts[j])

    cuts = data["cuts"]
    if (len(cuts) != 6 or not all(all(map(number, a)) for a in cuts)
            or not number(data["prior"]) or not vector(data["theta"], 4)
            or not vector(data["x"], 6) or not vector(data["ref"], 6)
            or not data["forest"]):
        raise ValueError("Invalid RelayBoost export")
    for tree in data["forest"]:
        todo = [0]
        reachable = set()
        while todo:
            i = todo.pop()
            if i >= len(tree) or len(tree[i]) not in (1, 6) or not number(tree[i][0]):
                raise ValueError("Missing or invalid tree node")
            reachable.add(i)
            if len(tree[i]) == 6:
                _, a, u, b, v, mask = tree[i]
                if (not split(a, u) or not split(b, v)
                        or type(mask) is not int or mask not in (12, 1, 2, 4, 8, 6)):
                    raise ValueError("Invalid predicate")
                todo.extend((2*i+1, 2*i+2))
        if any(node != [] and i not in reachable for i, node in enumerate(tree)):
            raise ValueError("Unexpected unreachable node")
    wanted = ("prior", "theta", "cuts", "forest", "x", "ref")
    return json.dumps({key: data[key] for key in wanted}, allow_nan=False, separators=(",", ":"))


def render(data: dict | None = None) -> bytes:
    if data is None:
        from research.capped246.portable import load
        data = load()
    return (PAGE.replace("__ENGINE__", ENGINE).replace("__UI__", UI)
            .replace("__MODEL__", _payload(data)).encode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Create Relay.html once")
    args = parser.parse_args()
    page = render()
    if args.build:
        with OUTPUT.open("xb") as file:
            file.write(page)
    if OUTPUT.read_bytes() != page:
        raise SystemExit("Relay.html differs from its reproducible rendering")
    print("Verified", OUTPUT, len(page), "bytes")


ENGINE = r"""
"use strict";
function relayEngine(data) {
  const {prior,theta,forest,cuts}=data, [a,c,d,e]=theta;
  const multipliers=[1+c,1+c+d,1+c+e];
  const sigmoid=f=>f>=0?1/(1+Math.exp(-f)):Math.exp(f)/(1+Math.exp(f));
  function score(x,t,steps) {
    if(x.length!==6 || !Array.from(x).every(Number.isFinite)) throw RangeError("Ожидаются шесть чисел");
    const parts=[0,0,0];
    let pairs=0;
    for(let i=steps?t:0, stop=steps?t+1:forest.length;i<stop;i++){
      const tree=forest[i];
      let k=0, node=tree[0], entered=false;
      parts[0]+=node[0];
      while(node.length!==1){
        const [s,j,r,l,h,mask]=node, u=cuts[j][r], v=cuts[l][h];
        const left=+(x[j]>u), right=+(x[l]>v);
        const branch=(mask>>(2*left+right))&1, child=2*k+1+branch;
        const part=entered?2:mask===12?0:1, raw=tree[child][0]-s;
        parts[part]+=raw;
        if(part===1){entered=true; pairs++;}
        if(steps) steps.push({node:k,child,j,u,l,v,mask,left,right,branch,part,
                              raw,relay:raw*multipliers[part],value:s,next:tree[child][0]});
        k=child;
        node=tree[k];
      }
    }
    const delta=parts[0]+parts[1]+parts[2];
    const raw=(steps?0:prior)+delta;
    const relay=(steps?0:prior+a)+(1+c)*delta+d*parts[1]+e*parts[2];
    return {raw,relay,parts,pairs};
  }
  const evaluate=x=>score(x,0,null);
  function trace(x,t) {
    if(!Number.isInteger(t) || t<0 || t>=forest.length) throw RangeError("Неизвестное дерево");
    const path=[], result=score(x,t,path), root=forest[t][0][0];
    return {...result,root,path,leaf:path.length?path[path.length-1].child:0};
  }
  function explain(x,ref) {
    // Bits index the original fields. Repeated tests read the same hybrid row.
    const game=Array.from({length:64},(_,mask)=>evaluate(
      Array.from({length:6},(_,j)=>mask&(1<<j)?x[j]:ref[j])));
    const rawPhi=[],relayPhi=[],partsPhi=[],coef=[1/6,1/30,1/60,1/60,1/30,1/6];
    for(let j=0;j<6;j++){
      const bit=1<<j, p=[0,0,0];
      let raw=0,relay=0;
      for(let m=0;m<64;m++){
        if(m&bit) continue;
        let r=0;
        for(let q=m;q;q&=q-1) r++;
        const before=game[m],after=game[m|bit],w=coef[r];
        raw+=w*(after.raw-before.raw);
        relay+=w*(after.relay-before.relay);
        for(let k=0;k<3;k++) p[k]+=w*(after.parts[k]-before.parts[k]);
      }
      rawPhi.push(raw);
      relayPhi.push(relay);
      partsPhi.push(p);
    }
    return {score:game[63],base:game[0],rawPhi,relayPhi,partsPhi};
  }
  return {sigmoid,evaluate,trace,explain,multipliers};
}
"""


UI = r"""
"use strict";
(()=>{
const model=JSON.parse(document.getElementById("model").textContent);
const engine=relayEngine(model), count=model.forest.length;
const $=id=>document.getElementById(id);
const names=["Возраст","Счётчик","Объём двигателя","Топливо","День осмотра","Месяц начала"];
const digits=[0,1,2,3,4,5].map(n=>new Intl.NumberFormat("ru-RU",{minimumFractionDigits:n,maximumFractionDigits:n}));
const fmt=(x,n=4)=>digits[n].format(Math.abs(x)<0.5*10**(-n)?0:x).replace("-","−");
function signed(x,n=4){
  const v=fmt(x,n);
  return x>0&&v!==fmt(0,n)?"+"+v:v;
}
const threshold=x=>Number.isInteger(x)?fmt(x,0):String(x).replace(".",",");
const pct=x=>fmt(engine.sigmoid(x)*100,2)+" %";
const badge=i=>`<span class="badge p${i}">${"UVW"[i]}</span>`;
const kind=["До первой пары","Первая пара","После первой пары"];
const bounds=[[0,36525],[1,1000000],[100,10000],[0,1],[0,6],[1,12]];
const labels=[null,null,null,["Бензин","Дизель"],
  ["Пн","Вт","Ср","Чт","Пт","Сб","Вс"],
  ["Январь","Февраль","Март","Апрель","Май","Июнь","Июль","Август","Сентябрь","Октябрь","Ноябрь","Декабрь"]];
const fieldText=["Возраст, дней","Счётчик","Объём, см³","Топливо","День осмотра","Месяц начала"];
const which=["Пример","Опора"];
const key=(r,i)=>(r?"ref":"x")+i;
function input(r,i){
  const [lo,hi]=bounds[i];
  const attrs=`id="${key(r,i)}" aria-label="${which[r]}. ${fieldText[i]}"`;
  if(!labels[i])return `<input ${attrs} type="number" step="1" inputmode="numeric" min="${lo}" max="${hi}" required>`;
  return `<select ${attrs}>${labels[i].map((s,k)=>`<option value="${lo+k}">${s}</option>`).join("")}</select>`;
}
$("fields").innerHTML=names.map((name,i)=>`<div class="field"><span>${fieldText[i]}</span>${input(0,i)}${input(1,i)}</div>`).join("");
$("view").innerHTML=`<option value="x">Прогноз примера</option><option value="ref">Прогноз опоры</option>`+
  names.map((s,i)=>`<option value="${i}">Вклад поля «${s}»</option>`).join("");
$("total").textContent=fmt(count,0);
$("number").max=count;
let x,ref,result,tree=0,focus=0,useRef=false;
const row=()=>useRef?ref:x;
const sum=vec=>vec.reduce((v,w)=>v+w,0);
function display(){
  const {base,score,rawPhi,relayPhi}=result;
  $("priorP").textContent=pct(score.raw);
  $("postP").textContent=pct(score.relay);
  $("change").textContent=signed(100*(engine.sigmoid(score.relay)-engine.sigmoid(score.raw)),2)+" п. п.";
  $("rawRef").textContent=pct(base.raw);
  $("refP").textContent=pct(base.relay);
  $("rawLogit").textContent=fmt(score.raw);
  $("relayLogit").textContent=fmt(score.relay);
  const max=Math.max(...rawPhi.map(Math.abs),...relayPhi.map(Math.abs))||1;
  function bar(v,style) {
    return `<i class="${style}" style="width:${49*Math.abs(v)/max}%;${v<0?"right":"left"}:50%"></i>`;
  }
  $("shap").innerHTML=names.map((name,i)=>`<div class="srow">
    <span><a href="#weightsCard" data-field="${i}" aria-label="Разложить вклад поля «${name}»">${name}</a></span>
    <div class="track" aria-hidden="true">${bar(rawPhi[i],"flat")}${bar(relayPhi[i],"relay")}</div>
    <span class="before" title="${rawPhi[i]}">${signed(rawPhi[i])}</span>
    <strong title="${relayPhi[i]}">${signed(relayPhi[i])}</strong></div>`).join("");
  $("sumRaw").textContent=signed(sum(rawPhi));
  $("sumRelay").textContent=signed(sum(relayPhi));
  $("refRaw").textContent=fmt(base.raw);
  $("refRelay").textContent=fmt(base.relay);
  $("check").textContent=(Math.max(Math.abs(base.raw+sum(rawPhi)-score.raw),
    Math.abs(base.relay+sum(relayPhi)-score.relay))<1e-10)?"Суммы проверены с точностью 10⁻¹⁰":"Суммы расходятся";
}
function components(){
  const sel=$("view").value, phi=sel!=="x"&&sel!=="ref";
  const obj=sel==="x"?result.score:result.base;
  const vec=phi?result.partsPhi[+sel]:obj.parts;
  const raw=phi?result.rawPhi[+sel]:obj.raw, relay=phi?result.relayPhi[+sel]:obj.relay;
  const [a,c,d,e]=model.theta;
  $("weights").innerHTML=`<div class="wrow"><span>Смещение</span>
      <span>${signed(phi?0:model.prior)}</span><span>${phi?"—":signed(a)}</span><b>${signed(phi?0:model.prior+a)}</b></div>`+
    vec.map((v,i)=>`<div class="wrow"><span>${badge(i)}${kind[i]}</span>
      <span>${signed(v)}</span><span>× ${fmt(engine.multipliers[i])}</span>
      <b>${signed(v*engine.multipliers[i])}</b></div>`).join("")+
    `<div class="wrow sum"><span>${phi?"Вклад Шепли":"Логит"}</span><b>${signed(raw)}</b>
      <span></span><b>${signed(relay)}</b></div>`;
  $("wNote").textContent=phi?"При замене поля смещение сокращается. Вклад каждой части усреднён по тем же подстановкам.":
    `Путей с парным условием для этой строки — ${obj.pairs} из ${count}. Смещение добавляется один раз ко всему ансамблю.`;
  $("theta").textContent=`a = ${fmt(a,5)} · c = ${fmt(c,5)} · d = ${fmt(d,5)} · e = ${fmt(e,5)}`;
}
function best(){
  let top=-1, at=0, long=false;
  for(let t=0;t<count;t++){
    const p=engine.trace(row(),t);
    if(!p.pairs) continue;
    const tail=p.path.some(s=>s.part===2);
    if((tail&&!long)||(tail===long&&Math.abs(p.parts[1])>top)){
      top=Math.abs(p.parts[1]); at=t; long=tail;
    }
  }
  return at;
}
const predicate=(j,u)=>names[j]+" > "+threshold(u);
const pathKind=m=>m===12?"Одно поле":m===6?"Разные ответы · XOR":"Одна комбинация";
function summarize(s){
  if(s.mask===12) return predicate(s.j,s.u);
  return names[s.j]+" и "+names[s.l].toLowerCase()+(s.mask===6?" · XOR":"");
}
function describe(p){
  const s=p.path[focus], slot=$("inspector");
  if(!s){
    slot.innerHTML="<h3>Только корень</h3><p>Значение дерева одинаково для всех строк.</p>";
    return;
  }
  const yn=b=>b?"Да":"Нет", direction=b=>b?"вправо":"влево";
  const cond=(i,j,u,b)=>`<div class="test"><b>${i}</b><span>${predicate(j,u)}
    <small>Значение ${fmt(row()[j],0)}${labels[j]?" · "+labels[j][row()[j]-bounds[j][0]]:""}</small></span><strong>${yn(b)}</strong></div>`;
  const pair=s.mask!==12;
  let matrix="";
  if(pair){
    const header=`<tr><th>A ↓ &nbsp; B →</th><th scope="col">Нет</th><th scope="col">Да</th></tr>`;
    const rows=[0,1].map(a=>`<tr><th scope="row">${yn(a)}</th>${[0,1].map(b=>{
      const hit=s.left===a&&s.right===b;
      return `<td class="${hit?"hit":""}">${hit?"✓ ":""}${direction((s.mask>>(2*a+b))&1)}</td>`;
    }).join("")}</tr>`).join("");
    matrix=`<table aria-label="Куда ведут ответы на оба вопроса">${header}${rows}</table>`;
  }
  slot.innerHTML=`<div class="mini">Шаг ${focus+1} · ${pathKind(s.mask)}</div>
    ${cond("A",s.j,s.u,s.left)}${pair?cond("B",s.l,s.v,s.right):""}
    ${matrix}<div class="choice">Ветка ${s.branch?"вправо":"влево"} · узел ${s.node} → ${s.child}</div>
    <p>Скачок от родителя к потомку</p><div class="arithmetic">${fmt(s.next,5)} − (${fmt(s.value,5)}) ≈ ${signed(s.raw,5)}</div>
    <p>Вес ${"UVW"[s.part]} даёт ${signed(s.raw,5)} × ${fmt(engine.multipliers[s.part],5)} ≈ <b>${signed(s.relay,5)}</b>.</p>`;
}
function traceView(reselect){
  const p=engine.trace(row(),tree);
  if(reselect)focus=Math.max(0,p.path.findIndex(s=>s.part===1));
  $("number").value=tree+1;
  $("previous").disabled=tree===0;
  $("next").disabled=tree===count-1;
  $("best").disabled=!(useRef?result.base:result.score).pairs;
  $("best").textContent=$("best").disabled?"У этой строки нет пар":"Найти путь с парой";
  $("trail").innerHTML=`<div class="trow"><span>${badge(0)}Корень</span><span>${signed(p.root,5)}</span>
      <span>${signed(p.root*engine.multipliers[0],5)}</span></div>`+
    p.path.map((s,i)=>`<button type="button" class="trow" data-step="${i}" aria-pressed="${i===focus}">
      <span>${badge(s.part)}<span>${summarize(s)}<small>Шаг ${i+1} · ${s.branch?"вправо":"влево"}</small></span></span>
      <span>${signed(s.raw,5)}</span><span>${signed(s.relay,5)}</span></button>`).join("")+
    `<div class="trow sum"><span>Лист ${p.leaf}</span><span>${signed(p.raw,5)}</span>
      <span>${signed(p.relay,5)}</span></div>`;
  describe(p);
}
function selectTree(t) {
  if(!Number.isInteger(t)||t<0||t>=count) throw RangeError("Номер дерева вне диапазона");
  tree=t;
  traceView(true);
}
function update(xx,rr,bestTree=false){
  x=xx.slice(); ref=rr.slice();
  result=engine.explain(x,ref);
  $("warning").hidden=true;
  display(); components();
  selectTree(bestTree?best():tree);
}
function set(xx,rr){
  if([xx,rr].some(v=>v.length!==6||v.some((q,i)=>!Number.isInteger(q)||q<bounds[i][0]||q>bounds[i][1])))
    throw RangeError("Проверьте значения полей");
  [xx,rr].forEach((v,r)=>v.forEach((q,i)=>$(key(r,i)).value=q));
  update(xx,rr,true);
}
$("fields").addEventListener("input",()=>{
  const vals=[0,1].map(r=>names.map((_,i)=>$(key(r,i))));
  for(const [r,fields] of vals.entries()){
    for(const [i,f] of fields.entries()){
      if(!f.validity.valid){
        const [lo,hi]=bounds[i];
        $("warning").textContent=`${which[r]}, ${names[i].toLowerCase()}. Нужно целое число от ${fmt(lo,0)} до ${fmt(hi,0)}. Показан последний верный расчёт.`;
        $("warning").hidden=false;
        return;
      }
    }
  }
  update(...vals.map(v=>v.map(field=>Number(field.value))));
});
$("swap").onclick=()=>set(ref,x);
$("copy").onclick=()=>set(x,x);
$("reset").onclick=()=>{
  useRef=false; $("source").value="x"; $("view").value="x";
  set(model.x,model.ref);
};
$("view").onchange=components;
$("shap").onclick=event=>{
  const field=event.target.closest("[data-field]");
  if(field){
    $("view").value=field.dataset.field;
    components();
  }
};
$("number").onchange=()=>selectTree($("number").validity.valid?(+$("number").value-1):tree);
$("previous").onclick=()=>selectTree(tree-1);
$("next").onclick=()=>selectTree(tree+1);
$("best").onclick=()=>selectTree(best());
$("source").onchange=()=>{useRef=$("source").value==="ref"; traceView(true);};
$("trail").onclick=event=>{
  const button=event.target.closest("[data-step]");
  if(!button) return;
  focus=Number(button.dataset.step);
  $("trail").querySelectorAll("[data-step]").forEach(b=>b.setAttribute("aria-pressed",b===button));
  describe(engine.trace(row(),tree));
};
window.Relay={engine,set,tree:selectTree,state:()=>({x:[...x],ref:[...ref],result,tree,focus,useRef})};
set(model.x,model.ref);
})();
"""


PAGE = r"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<meta name="referrer" content="no-referrer">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>RelayBoost · Прогноз и вклады Шепли на техосмотрах 2019 года</title>
<style>
:root{
 --ink:#142942;--muted:#52647a;--navy:#102d48;--teal:#026c60;--mint:#9aefdc;
 --accent:#234e85;--line:#dce4ec;--back:#f1f5f8;--soft:#f5f8fb;--paper:#fff;
 --r:18px;--pad:clamp(17px,2.1vw,29px)
}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:var(--back);font:15px/1.49 "Segoe UI",Roboto,Arial,sans-serif;font-variant-numeric:tabular-nums}
[hidden]{display:none!important}
h1,h2,h3,p{margin:0}h1,h2,h3{line-height:1.13;text-wrap:balance;font-weight:650}
h1{font-size:clamp(28px,3.15vw,43px);letter-spacing:-.043em}
h2{font-size:clamp(20px,2vw,26px);letter-spacing:-.03em}
h3{font-size:18px;letter-spacing:-.02em}
a{color:#205d8c;text-underline-offset:3px}
a:hover{color:var(--teal)}
p,li{color:var(--muted)}
b,strong{font-weight:650}
button,input,select{font:inherit;color:var(--ink);border:1px solid #becfdf;border-radius:8px;
  min-height:39px;background:white;padding:7px 10px;max-width:100%;min-width:0;font-variant-numeric:tabular-nums}
input,select{font-size:15px}
button{cursor:pointer;font-size:13px;font-weight:600;line-height:1.25;color:var(--accent)}
button:hover:not(:disabled),select:hover,input:hover{border-color:var(--teal);background:#effaf8}
button:disabled{opacity:.42;cursor:default}
button:focus-visible,select:focus-visible,input:focus-visible,a:focus-visible,summary:focus-visible{outline:3px solid #4285b8;outline-offset:3px}
input:invalid{border-color:#b9441e;color:#a52c08}
.wrap{width:min(1190px,94%);margin:auto}
header{background:var(--navy);color:#fff}
.head,.brand,.head nav,.line,.actions,.tools,.pager,.title,.trow>span:first-child,.wrow>span:first-child,.brand span{
 display:flex;align-items:center}
.head,.line,.title{justify-content:space-between}
.head{min-height:62px;gap:14px}.brand{gap:12px;font-size:19px;font-weight:700;letter-spacing:-.035em}
.brand span{font-size:13px;color:#c5d8ea;font-weight:500;letter-spacing:0;padding-left:13px;border-left:1px solid #56718c}
nav{gap:23px}nav a{font-size:13px;color:#e3eff9;text-decoration:none}
nav a:hover{color:var(--mint)}
.intro{padding:30px 0 23px}
.kicker,.mini{font-size:11.5px;text-transform:uppercase;letter-spacing:.11em;font-weight:700;color:var(--teal)}
.kicker{margin-bottom:7px}
.intro p{margin-top:11px;max-width:920px;font-size:16px}
.note{display:flex;align-items:flex-start;gap:9px;color:#754616;background:#fff3dc;
  border-radius:9px;margin:15px 0 0;padding:10px 13px;font-size:13px;width:fit-content}
.note svg{flex:0 0 auto;margin-top:1px}
.pair{display:grid;grid-template-columns:minmax(0, .87fr) minmax(0,1.22fr);gap:18px;align-items:start}
.card{background:var(--paper);border:1px solid var(--line);border-radius:var(--r);box-shadow:0 3px 7px #122d4a05;padding:var(--pad);min-width:0}
main>section+section{margin-top:20px}
section{scroll-margin:20px}
small,.small{font-size:13px;color:var(--muted)}
small{display:block;line-height:1.4}
.description{font-size:14px;max-width:770px;margin-top:8px}
.actions,.tools,.pager{gap:8px;flex-wrap:wrap}
.actions{margin-top:16px}
.title{gap:12px;flex-wrap:wrap}
.line{gap:8px;flex-wrap:wrap}
.accent{background:var(--teal);border-color:var(--teal);color:white}
.accent:hover:not(:disabled){background:#005448}
.field,.srow,.wrow,.trow{display:grid;align-items:center;gap:9px}
.field{grid-template-columns:minmax(0,1.17fr) repeat(2,minmax(0,1fr));font-size:14px}
.field span{line-height:1.27}
.field input,.field select{width:100%;height:41px;padding:7px}
.field :nth-child(2){background-color:#f1fbf8;border-color:#a9cfc5}
.field :nth-child(2):invalid{border-color:#b9441e}
.field+.field{margin-top:9px}
#fields{margin-top:9px}
.labels{font-size:12px;color:var(--muted);font-weight:600}
.field.labels{margin-top:18px}
.field.labels span:nth-child(2){color:var(--teal);background:none}
#warning{padding:11px;margin-top:9px;border-radius:7px;background:#fff1e0;font-size:13px;color:#923713}
#entry .small{margin-top:15px}
.output{padding:0;overflow:hidden}
.banner{background:linear-gradient(112deg,#183752,#12324c 51%,#0b444b);color:white;
  padding:22px var(--pad) 18px;font-size:14px}
.banner h2{color:#fff;font-size:19px;letter-spacing:-.015em}
.banner .mini{color:#bbe8e2;letter-spacing:.07em}
.scores{display:grid;grid-template-columns:1fr 1.07fr .95fr;column-gap:13px;align-items:end;margin:15px 0}
.scores>div{display:grid;gap:4px;line-height:1.2}
.scores span,.reference{color:#cfdee8;font-size:13px}
.scores b{font-size:clamp(26px,3vw,40px);font-weight:600;letter-spacing:-.045em;white-space:nowrap}
#postP{color:var(--mint)}
.scores #change{font-size:clamp(17px,1.8vw,23px);line-height:1.6;letter-spacing:-.035em}
.reference{border-top:1px solid #ffffff3d;padding-top:12px;display:flex;gap:8px;justify-content:space-between;flex-wrap:wrap}
.reference b{color:#fff}
.content{padding:21px var(--pad) 19px}
.content .small{margin:6px 0 12px}
.srow{grid-template-columns:1.02fr 1.6fr 72px 72px;font-size:14px;min-height:33px}
.srow>span:first-child{line-height:1.15}
.srow a{text-decoration-style:dotted;text-decoration-color:#93b2c5}
.srow a:hover{text-decoration-style:solid;text-decoration-color:currentColor}
.srow strong,.srow>*:nth-last-child(-n+2){text-align:right}
.srow strong{color:var(--teal)}
.srow.labels,.trow.labels,.wrow.labels{font-size:12px}
.srow .before{color:#476791}
.srow.labels>span:nth-child(2){text-align:center;font-weight:500}
.srow.labels>span:nth-last-child(-n+2)::before{content:"";display:inline-block;width:10px;height:7px;border-radius:2px;background:#86a3ca;margin-right:5px}
.srow.labels>span:last-child::before{background:#087868}
.track{height:30px;position:relative;background:linear-gradient(to right,#f3f6fa 49.7%,#becada 49.7% 50.3%,#f3f6fa 50.3%)}
.track i{position:absolute;height:8px;background:#86a3ca;top:5px;border-radius:2px}
.track .relay{top:16px;background:#087868}
.total{border-top:1px solid var(--line);padding-top:7px;margin-top:9px}
.total .srow{min-height:25px;font-size:13px}
.total .srow>span:first-child{grid-column:span 2}
.total .srow:last-child{font-weight:650;color:var(--navy)}
#check{margin-top:9px;color:var(--teal);font-size:12px}
#check::before{content:"";display:inline-block;border:3px solid #158879;border-radius:50%;margin:0 6px 2px 0}
.info{padding:13px 15px;background:#f0f6fb;border:1px solid #dfebf4;border-radius:10px;color:#385371;font-size:13px;margin-top:18px}
.step,.badge{font-weight:700}
.step{font-size:12px;color:var(--teal);letter-spacing:.1em;margin-bottom:8px}
.explain{display:grid;grid-template-columns:1.65fr 1fr;gap:32px;margin-top:20px}
.explain>div{min-width:0}
.wrow{grid-template-columns:2fr 1fr 1fr 1fr;min-height:42px}
.wrow>*,.trow>*{text-align:right}
.wrow>*:first-child,.trow>*:first-child{text-align:left;gap:10px}
.wrow>span:nth-child(3){color:#46658d}
.wrow>b:last-child,.trow>span:last-child{color:var(--teal)}
.wrow+.wrow{border-top:1px solid #edf1f5}
.badge{display:inline-grid;flex:0 0 25px;place-items:center;min-height:25px;border-radius:6px;font-size:13px}
.p0{color:#275a97;background:#e1edfe}.p1{color:#8e4806;background:#ffedd4}.p2{color:#5d4392;background:#efe9ff}
.sum{font-weight:650;border-top:1px solid var(--line)!important;padding:7px 0}
#wNote{margin-top:9px}
.side{background:var(--soft);border:1px solid #e6ecf2;border-radius:13px;padding:19px}
.side p{font-size:14px;margin-top:9px}
.side .mini{margin-bottom:10px}
#theta{font-size:12.5px;margin-top:12px;overflow-wrap:anywhere;color:#334e75}
.formula{line-height:1.8;font-size:15px;letter-spacing:.015em}
.tools{margin:20px 0;padding:12px 0;border-block:1px solid var(--line);justify-content:space-between}
.pager span{font-size:14px}
#number{width:78px;text-align:center;padding:6px}
.pager button{font-size:19px;min-width:39px;min-height:39px}
.path{display:grid;grid-template-columns:1.6fr 1fr;gap:30px;align-items:start}
.path>div{min-width:0}
.trow{grid-template-columns:minmax(0,1fr) repeat(2,94px);padding:11px 12px;width:100%;font-size:15px;
  border:1px solid transparent;letter-spacing:0;font-weight:500;line-height:1.35}
.trow.labels{padding-top:0;padding-bottom:5px;color:var(--muted)}
button.trow{border-color:#e0e7ef;margin:5px 0;background:#fcfdff}
button.trow[aria-pressed=true]{border-color:#20877a;background:#effaf7;box-shadow:inset 3px 0 #20877a}
.trow small{margin-top:3px}
.trow.sum{font-weight:650}
.test{display:grid;grid-template-columns:20px 1fr auto;align-items:start;gap:6px;margin:11px 0;font-size:14px}
.test strong,.choice{color:var(--teal)}
.test small{margin-top:2px}
table{width:100%;font-size:13px;text-align:center;border-collapse:collapse;background:#fff;margin:14px 0}
th,td{border:1px solid #d9e3ed;padding:7px 3px}th{font-weight:600;color:#3e5573}
td.hit{background:#0b7265;color:white;font-weight:650}
.choice{font-weight:600;border-top:1px solid var(--line);padding-top:10px;margin-top:14px}
.arithmetic{font-size:14px;margin-top:5px}
footer{padding:26px 8px 36px;max-width:950px}
footer p{font-size:13px;margin:7px 0}
noscript{display:block;padding:18px;margin:8px;color:#963800;background:white}
@media(min-width:1021px){#entry{position:sticky;top:16px}}
@media(max-width:1020px){
  .pair{display:flex;flex-direction:column;align-items:stretch;gap:15px}
  .output{display:contents}
  .banner{order:-1;border-radius:var(--r);padding-block:14px}
  .content{border:1px solid var(--line);border-radius:var(--r);background:white}
  .scores{margin:8px 0}
  .reference{padding-top:7px}
  #entry{scroll-margin:190px}
  .field input,.field select{scroll-margin-top:200px}
  .path,.explain{gap:18px;grid-template-columns:1.45fr 1fr}
  .trow{grid-template-columns:minmax(0,1fr) repeat(2,76px);font-size:14px;padding:10px 6px}
  .wrow{font-size:14px}
  .trow>*:first-child,.wrow>*:first-child{gap:6px}
  .srow{grid-template-columns:1fr 2fr 85px 85px}
  #entry{display:grid;grid-template-columns:1.1fr .9fr;gap:8px 24px;align-items:start}
  #entry .title,#entry .description{grid-column:span 2}
  .field.labels{margin-top:6px}
}
@media(max-width:780px){
  .path,.explain,#entry{display:block}
  #entry .description{margin:8px 0 16px}
  .side{margin-top:15px}
  .head nav{display:none}
  .trow{grid-template-columns:minmax(0,1fr) repeat(2,85px)}
  .srow{grid-template-columns:1fr 1.55fr 66px 66px}
  .scores b{font-size:29px}
  .scores #change{font-size:18px}
}
@media(max-width:540px){
 :root{--pad:15px;--r:13px}
 .head{min-height:49px}.brand{font-size:17px}
 .intro{padding:21px 2px 15px}.intro p{font-size:14px}
 .note{font-size:12px}
 .description,.small{font-size:13px}
 .field{gap:6px;font-size:13px;grid-template-columns:1fr 1.05fr 1.05fr}
 .field input,.field select{font-size:15px;padding:6px 3px}
 .srow{font-size:12.5px;grid-template-columns:1fr 1.1fr 52px 52px;gap:5px;min-height:36px}
 .srow.labels,.wrow.labels,.trow.labels{font-size:11px}
 .srow.labels>span:nth-child(2){font-size:0}
 .srow.labels>span:nth-child(2)::after{font-size:12px;content:"−    0    +" ;white-space:pre}
 .srow.labels>span:nth-last-child(-n+2)::before{width:7px;margin-right:3px}
 .total .srow{font-size:12px}
 .actions{gap:6px}
 .actions button{font-size:12px;padding:6px 8px}
 .scores{grid-template-columns:1fr 1fr 1.07fr;gap:7px}
 .scores b{font-size:clamp(18px,5.6vw,27px)}
 .scores span{font-size:12px}
 .scores #change{font-size:clamp(14px,4.2vw,20px)}
 .banner .mini{display:none}
 .banner h2{font-size:16px}
 .reference{font-size:12px}
 .wrow{font-size:12px;gap:6px;grid-template-columns:1.7fr .98fr 1.1fr 1fr;min-height:46px}
 .wrow>*:first-child{line-height:1.1}
 .badge{flex-basis:20px;min-height:22px;font-size:12px}
 .side{padding:14px}
 .tools{justify-content:flex-start}
 .trow{grid-template-columns:minmax(0,1fr) repeat(2,64px);font-size:12.5px;gap:5px}
 .trow small{font-size:11px}
 .pager{gap:6px}.pager button{min-width:36px}
 input[type=number]{appearance:textfield}
 input[type=number]::-webkit-inner-spin-button{appearance:none;margin:0}
}
@media(max-width:365px){
 .srow{font-size:11.5px;grid-template-columns:1fr .9fr 46px 46px}
 .srow.labels>span:nth-child(2)::after{content:"0"}
 .trow{grid-template-columns:minmax(0,1fr) repeat(2,55px);font-size:11.5px;padding:8px 3px}
 .wrow{font-size:11px;gap:3px}
 .field input,.field select{font-size:13px}
 .pager span{font-size:12px}
 #number{width:58px}
}
@media screen and (max-width:1020px) and (min-height:650px){
 .banner{position:sticky;z-index:2;top:0}
}
@media print{
 body{background:white}
 .card{break-inside:avoid}
 #entry{position:static}
 nav,.actions{display:none}
 *{print-color-adjust:exact}
}
</style>

</head>
<body>
<header>
 <div class="wrap head">
  <div class="brand">
   <svg width="35" height="27" viewBox="0 0 35 27" aria-hidden="true">
    <g fill="none" stroke-width="2.4" stroke-linecap="round"><path stroke="#b8d5ff" d="M2 14h10V5h9"/><path stroke="#95e6ce" d="M12 14v8h9V12h11"/></g>
    <circle cx="21" cy="5" r="3" fill="white"/><circle cx="32" cy="12" r="3" fill="#95e6ce"/><circle cx="21" cy="22" r="3" fill="#ffc48e"/>
   </svg>
   RelayBoost <span>Исследование 246</span>
  </div>
  <nav aria-label="На странице">
   <a href="#entry">Пример</a><a href="#weightsCard">Калибровка</a><a href="#treeCard">Путь в дереве</a><a href="#data">Данные</a>
  </nav>
 </div>
</header>
<noscript>Для расчёта прогноза и вкладов включите JavaScript в браузере.</noscript>
<main class="wrap">
 <div class="intro">
  <div class="kicker">Техосмотр MOT · Великобритания · 2019</div>
  <h1>Из чего складывается прогноз техосмотра</h1>
  <p>Модель оценивает вероятность того, что автомобиль не пройдёт проверку с первого раза
   или потребуется исправление на месте. Сравните один и тот же ансамбль до и после калибровки.</p>
  <div class="note"><svg width="17" height="17" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true">
    <circle cx="10" cy="10" r="8"/><path d="M10 9v6M10 5v2"/></svg>
   Исследовательская иллюстрация на данных 2019 года. Не используйте её для принятия решений или оценки безопасности автомобиля.
  </div>
 </div>
 <section class="pair" aria-label="Поля и расчёт">
  <article class="card" id="entry">
   <div class="title"><h2>Пример и опора</h2><button id="reset">Сбросить</button></div>
   <p class="description">Измените любое значение. Пример задаёт прогноз, а опора определяет точку отсчёта для вкладов.</p>
   <div>
    <div class="field labels"><span>Поле</span><span>Пример</span><span>Опора</span></div>
    <div id="fields"></div>
    <div role="alert" id="warning" hidden></div>
   </div>
   <div>
    <div class="actions">
     <button id="swap" class="accent">Поменять местами</button>
     <button id="copy">Пример → опора</button>
    </div>
    <p class="small">Возраст указан на день осмотра. Показание счётчика взято без пересчёта единиц. Последнее поле — месяц начала эксплуатации автомобиля.</p>
    <div class="info">Оба исходных примера придуманы. Сочетания полей могут не встречаться в реестре. Все вычисления идут в этом окне, без передачи данных.</div>
   </div>
  </article>
  <article class="card output">
   <div class="banner">
    <div class="line"><h2>Вероятность проблемы</h2><span class="mini">Пример</span></div>
    <div class="scores" aria-live="polite" aria-atomic="true">
     <div><span>До · Flat</span><b id="priorP"></b></div>
     <div><span>После · Relay</span><b id="postP"></b></div>
     <div><span>Изменение</span><b id="change"></b></div>
    </div>
    <div class="reference"><span>Опора · до и после</span><b><span id="rawRef"></span> &nbsp;→&nbsp; <span id="refP"></span></b></div>
   </div>
   <div class="content">
    <h2>Вклады Шепли</h2>
    <p class="small">Вправо от нуля — вклад в рост логита относительно опоры, влево — в снижение.
     Нажмите на название поля, чтобы увидеть его вклад по частям.</p>
    <div class="srow labels"><span>Поле</span><span>− &nbsp;&nbsp; 0 &nbsp;&nbsp; +</span><span>До</span><span>После</span></div>
    <div id="shap"></div>
    <div class="total">
     <div class="srow"><span>Логит опоры</span><span id="refRaw"></span><strong id="refRelay"></strong></div>
     <div class="srow"><span>Сумма вкладов</span><span id="sumRaw"></span><strong id="sumRelay"></strong></div>
     <div class="srow"><span>Логит примера</span><span id="rawLogit"></span><strong id="relayLogit"></strong></div>
    </div>
    <div id="check"></div>
   </div>
  </article>
 </section>
 <section class="card" id="weightsCard">
  <div class="step">01 &nbsp; / &nbsp; ВЕСА</div>
  <div class="title">
   <h2>Что меняет калибровка</h2>
   <select id="view" aria-label="Разложить прогноз или вклад поля"></select>
  </div>
  <p class="description">В каждом дереве найдём первое условие, которое проверяет сразу два поля.
    Одна и та же поправка действует на все скачки своего типа. Выберите строку или вклад отдельного поля.</p>
  <div class="explain">
   <div>
    <div class="wrow labels"><span>Часть</span><span>До</span><span>Действие</span><span>После</span></div>
    <div id="weights"></div>
    <p class="small" id="wNote"></p>
   </div>
   <aside class="side">
    <h3>Три части одного логита</h3>
    <p>В U входят корни и шаги до первой пары, в V — переход по ней, в W — все следующие шаги, даже по одному полю. Путь без пары целиком попадает в U.</p>
    <p>Пусть b — исходное смещение. После калибровки получим</p>
    <div class="formula">b + a + (1 + c) · (U + V + W) + d · V + e · W</div>
    <div id="theta"></div>
   </aside>
  </div>
 </section>
 <section class="card" id="treeCard">
  <div class="step">02 &nbsp; / &nbsp; ПУТЬ</div>
  <h2>Как одно дерево пришло к ответу</h2>
  <p class="description">Нажмите на шаг, чтобы разобрать условие и переход к потомку. При калибровке маршрут остаётся тем же.
   Вклад дерева указан без общего смещения ансамбля.</p>
  <div class="tools">
   <div class="pager">
    <span>Дерево</span>
    <button id="previous" aria-label="Предыдущее дерево">‹</button>
    <input id="number" aria-label="Номер дерева" type="number" inputmode="numeric" min="1" step="1" required>
    <span>из <b id="total"></b></span>
    <button id="next" aria-label="Следующее дерево">›</button>
   </div>
   <div class="actions" style="margin-top:0">
    <select id="source" aria-label="Какую строку провести по дереву"><option value="x">Пример</option><option value="ref">Опора</option></select>
    <button id="best" title="Максимальный по модулю первый парный скачок среди путей с продолжением, если они есть">Найти путь с парой</button>
   </div>
  </div>
  <div class="path">
   <div>
    <div class="trow labels"><span>Переход</span><span>Скачок до</span><span>После</span></div>
    <div id="trail"></div>
    <p class="small">В первой строке указано значение корня. Каждый скачок равен разности значений потомка и родителя. Их сумма с корнем даёт значение листа.</p>
   </div>
   <aside class="side" id="inspector" aria-live="polite"></aside>
  </div>
  <div class="info">Равенство порогу даёт ответ «нет». В дереве топливо кодируется как 0 для бензина и 1 для дизеля, дни недели идут от 0 в понедельник до 6 в воскресенье, месяцы от 1 до 12.</div>
 </section>
 <footer id="data">
  <h3>Как читать результат</h3>
  <p>Шесть полей дают 64 способа составить строку из примера и опоры. Для каждого поля перебираются все наборы уже заменённых полей и усредняется изменение логита при добавлении этого поля с весами Шепли.
   Это точный перебор с округлением при вычислении и выводе. Логит f — натуральный логарифм отношения вероятности проблемы к вероятности её отсутствия.
   Вероятность получается из логита по формуле 1 / (1 + exp(−f)).</p>
  <p>Разбиение на U, V, W зависит от того, как записаны деревья. Ни эти части, ни вклады Шепли не показывают причинного действия признаков. Смена опоры может изменить величину и знак вклада.</p>
  <p>В выборке — первая обычная проверка в 2019 году для отобранных бензиновых и дизельных автомобилей класса 4.
   Метка 1 объединяет F (не пройдена) и PRS (исправление на месте), метка 0 обозначает P (пройдена). После исправления на месте автомобиль может пройти осмотр.
   Для построения использованы 1 103 294 проверки с января по август, для подбора и калибровки — 281 744 проверки в сентябре и октябре. Перенос на другие годы здесь не проверяется.</p>
  <p>Источник данных — <a href="https://ckan.publishing.service.gov.uk/dataset/anonymised_mot_test" rel="noopener noreferrer" target="_blank">Department for Transport, Anonymised MOT tests and results</a>.
   <span lang="en">Contains public sector information licensed under the <a href="https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/" target="_blank" rel="noopener noreferrer">Open Government Licence v3.0</a>.</span></p>
 </footer>
</main>
<script type="application/json" id="model">__MODEL__</script>
<script id="algorithm">__ENGINE__</script>
<script id="ui">__UI__</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
