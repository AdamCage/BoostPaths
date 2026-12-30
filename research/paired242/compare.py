"""An offline, self-contained view of the primary study panel."""
import csv
import json
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parents[2]/"results/242"


def render():
    cfg = json.loads((OUT/"protocol.json").read_bytes())
    names = cfg["modes"]+cfg["controls"]
    fields = ("logloss","auc","brier","fraction90","top3","mask_win")
    data = {}
    with (OUT/"tasks.csv").open("r",encoding="utf-8",newline="") as stream:
        for record in csv.DictReader(stream):
            data.setdefault(record["task"],{})[record["model"]] = [float(record[f]) for f in fields]
    if len(data)!=108 or any(set(row)!=set(names) for row in data.values()):
        raise ValueError("Incomplete panel")
    if any(not t.replace("_","").replace("-","").isalnum() for t in (*data,*names)):
        raise ValueError("Unexpected label")
    blob = json.dumps([names,data,cfg["cohorts"]["large"]],allow_nan=False,separators=(",",":"))
    return PAGE.replace("@DATA@",blob.replace("<",r"\u003c")).encode()


PAGE = r"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Качество и устойчивость · BoostPaths 242</title>
<style>
*{box-sizing:border-box}
body{background:#f8f8f4;color:#142e40;font:16px/1.48 system-ui,sans-serif;margin:0}
main{width:min(1120px,93%);margin:24px auto 60px}
header{border-bottom:2px solid #006957;display:flex;justify-content:space-between;color:#006957;font:bold 12px monospace;letter-spacing:1.6px;padding:0 0 12px}
h1{font:normal clamp(31px,5vw,55px)/1.07 Georgia,serif;letter-spacing:-.03em;margin:19px 0 9px}
p{color:#486276;max-width:84ch;margin:10px 0}
nav,.summary{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:20px 0}
label{color:#006957;font-size:13px;font-weight:650;display:block;min-width:0}
select,input{font:16px system-ui;display:block;width:100%;background:white;color:#142e40;border:1px solid #aebfc2;padding:10px 7px;border-radius:6px;margin-top:6px}
.summary{background:#e8f2ef;border-block:1px solid #c5dcd5;padding:16px 21px;gap:14px}
.summary div{font-size:13px;color:#305260}
strong{font:normal 30px Georgia,serif;display:block;color:#006454;font-variant-numeric:tabular-nums;margin-top:4px}
h2{font:normal 26px Georgia,serif;margin:18px 0 5px}
figure{margin:0;min-width:0}
.layout{display:grid;grid-template-columns:minmax(0,2fr) minmax(295px,1fr);gap:20px;align-items:start}
svg{width:100%;display:block;background:white;border:1px solid #d5dfe0;border-radius:8px;margin-top:12px}
svg text{font:13px system-ui;fill:#415765}
circle{cursor:pointer;stroke:white;stroke-width:1;opacity:.73}
circle:hover,circle.active{stroke:#0e2838;stroke-width:2.4;opacity:1}
aside{padding:9px 18px 16px;border:1px solid #cbd9db;border-radius:8px;background:white;margin-top:12px}
aside h2{color:#006454;margin:5px 0 11px;overflow-wrap:anywhere}
table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
th,td{text-align:right;border-bottom:1px solid #d9e3e3;padding:9px 6px}
th:first-child,td:first-child{text-align:left}
th{color:#50697b;font-weight:600;overflow-wrap:anywhere}
button{color:#006454;border:0;background:transparent;cursor:pointer;font:inherit;padding:0;text-decoration:underline;text-underline-offset:3px}
small{display:block;color:#496377;font-size:13px;line-height:1.5;margin:10px 0}
.scroll{overflow:auto;max-height:405px;background:#fff;border:1px solid #d5dfe0;border-radius:8px}
.scroll th{position:sticky;top:0;background:#edf3f1;white-space:nowrap}
tr.sel{background:#e4f3ee}
@media(max-width:780px){nav,.summary{grid-template-columns:repeat(2,minmax(0,1fr))}.layout{grid-template-columns:1fr;gap:0}strong{font-size:24px}.summary{padding:12px}aside{padding:8px}.scroll table{min-width:660px}svg text{font-size:16px}}
</style></head>
<body><main>
<header><span>BOOSTPATHS</span><span>242 · 108 ЗАДАЧ</span></header>
<h1>Точность и устойчивость объяснений</h1>
<p>Каждая точка — одна задача. Правее нуля у первой модели ниже log loss, выше нуля чаще совпадают три ведущих признака при повторном обучении. В правом верхнем секторе лучше оба показателя.</p>
<nav>
<label>Первая модель<select id="a"></select></label>
<label>Соперник<select id="b"></select></label>
<label>Обучающая выборка<select id="size"><option value="all">Все задачи</option><option value="large">От 10 тысяч строк</option><option value="small">До 10 тысяч строк</option></select></label>
<label>Фильтр по названию<input type="search" id="search" placeholder="Например, reef"></label>
</nav>
<div class="summary" aria-live="polite">
<div>Победы по log loss<strong id="wins"></strong></div><div>Победы по тройке<strong id="stable"></strong></div>
<div>Выиграны обе метрики<strong id="both"></strong></div><div>Снижение log loss<strong id="loss"></strong></div>
</div>
<section class="layout"><figure><svg id="plot" viewBox="0 0 680 385" role="img" aria-label="Снижение потери и прирост устойчивости по задачам"></svg>
<small>Оси симметричны. Для видимости малых отличий расстояние от нуля пропорционально корню из модуля разности. Выберите точку или название в таблице для просмотра исходных чисел.</small></figure>
<aside id="detail"></aside></section>
<h2>Задачи по разнице в потерях</h2>
<small>Чем больше выигрыш, тем выше строка. Устойчивость дана в процентах. Буквы A и B обозначают модели в порядке выбора.</small>
<div class="scroll"><table><thead><tr><th>Источник</th><th>Log loss A</th><th>Log loss B</th><th>Снижение</th><th>Тройка A</th><th>Тройка B</th><th>Прирост, п.п.</th></tr></thead><tbody id="list"></tbody></table></div>
<small>Показаны средние двух запусков на общей тестовой выборке. Доля полей измеряет покрытие 90 % абсолютных вкладов. При замене сравнивается изменение логита для ведущих групп и случайных троек. Ничья в пределах 10⁻¹² не считается победой. Все задачи использованы при разработке. Библиотечные ориентиры из архива, время обучения в этом опыте не выравнивали. Выбор подмножеств служит для разведочного анализа.</small>
</main>
<script>
const [names,data,large]=@DATA@, $=key=>document.getElementById(key);
const fmt=(x,n=6)=>x.toFixed(n).replace(".",","), clean=x=>Math.abs(x)<=1e-12?0:x;
const label=n=>({catboost:"CatBoost",lightgbm:"LightGBM",xgboost:"XGBoost"})[n]||n;
for(const key of ["a","b"]) for(const n of names) $(key).add(new Option(label(n),n));
$("a").value="four";$("b").value="catboost";
let rows=[],active="";
function detail(id){
 active=id;
 for(const el of document.querySelectorAll("circle.active,tr.sel"))el.classList.remove("active","sel");
 if(!rows.length){$("detail").textContent="Нет задач по этому фильтру.";return}
 let t=rows.find(v=>v.name===id);
 $("pt"+t.i)?.classList.add("active");$("row"+t.i).classList.add("sel");
 let labels=["Log loss ↓","AUC ↑","Brier ↓","Доля полей ↓","Тройка ↑","Замена ↑"];
 let val=(a,i)=>i<3?fmt(a[i]):fmt(a[i]*100,2)+"%";
 $("detail").innerHTML='<h2>'+t.name+'</h2><table><tr><th>Метрика</th><th>A</th><th>B</th></tr>'+labels.map((n,i)=>'<tr><td>'+n+'</td><td>'+val(t.a,i)+'</td><td>'+val(t.b,i)+'</td></tr>').join("")+'</table><small>A · '+label($("a").value)+'<br>B · '+label($("b").value)+'</small>';
}
function update(){
 const s=$("size").value,term=$("search").value.trim().toLowerCase();
 rows=Object.entries(data).filter(([n])=>(s==="all"||(s==="large")===large.includes(n))&&n.toLowerCase().includes(term)).map(([name,v])=>{
 const a=v[$("a").value],b=v[$("b").value];return {name,a,b,x:clean(b[0]-a[0]),y:clean(a[4]-b[4])*100}
 }).sort((l,r)=>r.x-l.x||l.name.localeCompare(r.name));
 const count=f=>rows.filter(f).length+" / "+rows.length;
 $("wins").textContent=count(t=>t.x>0);$("stable").textContent=count(t=>t.y>0);$("both").textContent=count(t=>t.x>0&&t.y>0);
 $("loss").textContent=rows.length?fmt(rows.reduce((v,t)=>v+t.x,0)/rows.length):"—";
 let dx=Math.max(.00001,...rows.map(t=>Math.abs(t.x))),dy=Math.max(.1,...rows.map(t=>Math.abs(t.y)));
 const pos=x=>Math.sign(x)*Math.sqrt(Math.abs(x));
 let chart='<rect x="354" y="29" width="297" height="144" fill="#e6f4eb"/><path d="M56 173H652 M354 29V318" stroke="#799097"/><text x="54" y="18">Прирост устойчивости, п.п.</text>';
 for(let a of [-1,-.5,0,.5,1]){
 let b=a*Math.abs(a);chart+='<text x="'+(354+288*a)+'" y="341" text-anchor="middle">'+fmt(b*dx,5)+'</text>';
 chart+='<text x="51" y="'+(178-137*a)+'" text-anchor="end">'+fmt(b*dy,1)+'</text>';
 }
 chart+='<text x="354" y="371" text-anchor="middle">Снижение log loss</text>';
 $("list").innerHTML=rows.map((t,i)=>{
 t.i=i;chart+='<circle id="pt'+i+'" cx="'+(354+288*pos(t.x/dx))+'" cy="'+(173-137*pos(t.y/dy))+'" r="5.6" fill="'+(t.x>0&&t.y>0?"#007663":t.x<0?"#b44b23":"#50709b")+'"><title>'+t.name+' · '+fmt(t.x)+' / '+fmt(t.y,2)+' п.п.</title></circle>';
 return '<tr id="row'+i+'"><td><button>'+t.name+'</button></td><td>'+fmt(t.a[0])+'</td><td>'+fmt(t.b[0])+'</td><td>'+fmt(t.x)+'</td><td>'+fmt(t.a[4]*100,2)+'</td><td>'+fmt(t.b[4]*100,2)+'</td><td>'+fmt(t.y,2)+'</td></tr>'
 }).join("");
 $("plot").innerHTML=chart;
 rows.forEach(t=>{for(const key of ["pt","row"])$(key+t.i).onclick=()=>detail(t.name)});
 detail(rows.some(t=>t.name===active)?active:rows[0]?.name);
}
for(const k of ["a","b","size","search"])$(k).addEventListener("input",update);
update();
</script></body></html>
"""

if __name__=="__main__":
    path = OUT/"Compare.html"
    if sys.argv[1:]==["--build"]:
        with path.open("xb") as f:
            f.write(render())
    if path.read_bytes()!=render():
        raise ValueError("242 panel differs from generator")
