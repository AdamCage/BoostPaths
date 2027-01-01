"use strict";
const $=id=>document.getElementById(id);
const db=JSON.parse($("source").textContent),cards=db.cards,sets=db.sets,choice=db.selected;
const esc=x=>String(x??"").replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;").replaceAll("'","&#39;");
const url=x=>encodeURIComponent(x);
const git=`https://github.com/AdamCage/BoostPaths/blob/${db.snapshot}/`;
const nav={overview:"Обзор",history:"Реестр",graph:"Генеалогия",compare:"Сравнение",cost:"Затраты",ablation:"Абляции",changes:"Устойчивость",files:"Таблицы"};
const runs={D:"D · Разработка",S:"S · Выбор",H:"H · Подтверждение",factorial:"Факторы 261–262",trajectory:"Штраф пути",tree_controls:"Разбиения и листья",interactions:"Взаимодействия",cohort_controls:"Группы и веса",field_refit:"Переоценка",maxbias_control:"Поправка максимума",catboost_guard:"Категории в CatBoost"};
const modes={budget:"Основной · B",short:"Короткий · 0,25B",long:"Длинный · 4B",fixed:"Один профиль",uncalibrated:"Без внешней калибровки",six:"Шесть профилей",numeric:"Числовая матрица",exchangeable:"Без хронологии"};
const types={inherits:"Наследование",ablation_of:"Абляция",replicates:"Повтор проверки",reuses_data:"Общие данные",contradicts:"Противоречие",replaces:"Замена"};
const hues=["#126f63","#3d65ad","#795694","#7b8896","#b74927","#996011"];
const phases=[[70,"Траектории и поиск"],[114,"Смеси и геометрия"],[164,"Таблицы и пороги"],[209,"Ветвление и маршруты"],[239,"Контексты и вклады"],[252,"Общий порог"],[259,"Формулы и перенос"],[265,"Калибровка и совпадения"]];
const status={reviewed:"Разобрано",partial:"Частично",missing:"Пробел",reserved:"Резерв"};
const phase=c=>phases.findIndex(([end])=>+c.id<=end), phaseName=i=>`${String((phases[i-1]?.[0]||0)+1).padStart(3,"0")}–${String(phases[i][0]).padStart(3,"0")}`;
const card=Object.fromEntries(cards.map(c=>[c.id,c]));
const links=cards.flatMap(c=>c.links.map(([kind,to])=>({from:c.id,to,kind})));
const families=[...new Set(cards.map(c=>c.family))], subjects=cards.filter(c=>c.status==="reviewed");
const cand=db.candidates.filter(c=>c.eligible);
const selectedStudies=new Set(cand.map(c=>c.id.match(/\d{3}$/)?.[0]||"254"));
const byLabel=(xs,key)=>Object.fromEntries(xs.map(x=>[x,key[x]||x]));
const unique=xs=>[...new Set(xs)];
const count=(n,label)=>`<span class="tag">${n} ${label}</span>`;
const have=x=>x!==null&&x!==undefined&&x!==""&&Number.isFinite(+x);
const num=(x,d=5)=>have(x)?(+x).toFixed(d).replace("-", "−").replace(".",","):"—";
const delta=(x,d=6)=>have(x)?((+x>db.rule.tie?"+":"")+num(Math.abs(+x)<=db.rule.tie?0:+x,d)):"—";
const sign=x=>!have(x)?null:Math.abs(+x)<=db.rule.tie?0:x<0?-1:1;
const state=x=>sign(x)<0?"win":sign(x)>0?"loss":"";
const diff=x=>`<span class="${state(x)}">${delta(x)}</span>`;
const tag=(s,cls="")=>`<mark class="${cls}">${esc(s)}</mark>`;
const doc=(name,caption)=>db.docs.includes(name)?`<a href="../../../research/consolidation/${esc(name)}.md">${esc(caption||name)}</a>`:"";
const csv=(name,caption)=>`<a href="${esc(name)}.csv" download>${esc(caption||name)}.csv</a>`;
const linkCard=id=>`<a href="#history/${id}">${id}</a>`;
const evidence=ref=>{const p=ref.lastIndexOf(":"),f=ref.slice(0,p).split("/").map(url).join("/");return `<a href="${git}${f}#L${ref.slice(p+1)}" target="_blank" rel="noopener">${esc(ref)}</a> <a class="small" href="../../../${f}" title="Открыть файл из локальной копии" target="_blank" rel="noopener">локально</a>`};
const label=(s,html,cls="")=>`<label class="${cls}">${s}${html}</label>`;
const select=(key,values,selected,cap)=>label(cap,`<select data-change="${key}">${Object.entries(values).map(([v,s])=>`<option value="${esc(v)}"${v===selected?" selected":""}>${esc(s)}</option>`).join("")}</select>`);
const btn=(action,text,value="",pressed)=>`<button data-action="${esc(action)}" data-value="${esc(value)}"${pressed===undefined?"":` aria-pressed="${pressed}"`}>${esc(text)}</button>`;
const row=(s,cls="")=>`<div class="row ${cls}">${s}</div>`,bar=s=>`<div class="toolbar">${s}</div>`;
const panel=(h,s,extra="")=>`<section class="panel"><div class="head"><h2>${h}</h2>${extra}</div>${s}</section>`;
const note=s=>`<div class="note">${s}</div>`,hint=s=>`<p class="hint">${s}</p>`;
const heading=(label,h,text)=>`<div class="kicker">${label}</div><h1>${h}</h1><p class="lead">${text}</p>`;
const tbl=(heads,rows,cls="")=>`<div class="scroller" tabindex="0"><table class="${cls}"><thead><tr>${heads.map(s=>`<th scope="col">${s}</th>`).join("")}</tr></thead><tbody>${rows.map(r=>Array.isArray(r)?`<tr>${r.map(v=>`<td>${v}</td>`).join("")}</tr>`:r).join("")}</tbody></table>${!rows.length?'<p class="empty">Нет подходящих строк.</p>':""}</div>`;
const swatch=(color,label)=>`<span><i class="swatch" style="background:${color}"></i>${esc(label)}</span>`;
for(const set of Object.values(sets)) for(const [key,[fields,...rows]] of Object.entries(set.tables)){
  set[key]=rows.map(r=>Object.fromEntries(fields.map((f,i)=>[f,r[i]])));
}
const official=["D","S","H"],available=official.filter(k=>sets[k]),extra=Object.keys(sets).filter(k=>!official.includes(k));
const prefs={panel:available[0]||"D",mode:"budget",ref:"catboost",focus:choice.budget||"",unit:"tasks",metric:"delta",order:"loss",sort:false,q:"",family:"",status:"",era:"",relation:"",ab:extra[0],slice:"",abref:"",abmode:"",historyStudy:"",allCosts:false};
let page,current,local=[],detail;
function abstract(){
 const d=db.decisions, selected=choice.budget;
 return `${heading("История проекта и независимые проверки","Как выбирали модель BoostPaths","Разделяем результаты прежних работ, общий турнир процедур и проверку переноса. Каждую оценку можно проследить до источника.")}
 <div class="hero"><div>${panel("Решение по этапам",official.map(k=>{
 const r=d[k], ready=sets[k];
 const outcome=!ready?"Нет оценки в этой версии отчёта":k==="D"?`Лидер C · ${selected||"решение открыто"}${r?.u?"  /  сборка U · "+r.u:""}`:k==="S"?(r?.winner?`${r.winner}${r.c===r.u?" · C и U совпали, сравнения с собой нет":r.winner===r.u?" · замена принята":" · сохраняем C"}`:"Нет зафиксированного решения"):(r?.superiority?"Пройдены три проверки превосходства":r?.descriptive_only?"Только описательная оценка":r?"Превосходство не подтверждено":"Нет зафиксированного решения");
 const n=ready?.ranking.filter(x=>x.mode==="budget")||[];
 return `<div class="head"><div><div class="overline">${runs[k]}</div><h3>${esc(outcome)}</h3>${n.length?`<small>Методы ${n.length} · семьи ${n[0].families} · задачи ${n[0].tasks} · фолды ${n[0].folds}${k==="H"&&r?.required?" · нужно семей "+esc(r.required):""}</small>`:""}</div>${ready?`<a class="action" href="#compare/${k}">Открыть →</a>`:tag("Открытый этап")}</div>`;
 }).join("")+hint("D используется для поиска. Решение S не заменяет подтверждение на новых источниках H. Ни одна цифра архива не входит в новый рейтинг."))}
 </div><aside class="ledger"><div><h3>${subjects.length} из ${cards.length} позиций разобраны</h3><p class="small">Линии исследования · ${unique(subjects.map(c=>c.family)).length} &nbsp; Связи · ${links.length}</p></div><div><h3>Претенденты на роль C · ${cand.length}</h3><p class="small">Допуск — возможность участвовать при полном покрытии. Для сравнения также предусмотрены три библиотеки и простые ориентиры.</p></div>
 <div><h3>Как читать разность</h3><p class="small">Δ = Log Loss кандидата − Log Loss контроля. <b class="win">Минус означает выигрыш</b>, <b class="loss">плюс — проигрыш</b>. Голосуют семейства первичного происхождения.</p></div>
 ${row('<a class="action filled" href="#graph">Генеалогия →</a><a class="action" href="#history">Реестр</a>')}</aside></div>
 ${overviewPairs()}
 ${panel("Восемь поколений",`<div class="legend">${swatch("#b4d7ce","Проверенная позиция")}${swatch("#126f63","Источник кандидата C")}${swatch("#cc8951","Вне среза")}</div><div class="era-grid">${phases.map(([,title],i)=>`<div class="era"><small>${phaseName(i)}</small><h3>${title}</h3>${row(cards.filter(c=>phase(c)===i).map(c=>`<a href="#history/${c.id}" aria-label="${esc(c.id+" "+c.title)}" title="${esc(c.id+" · "+c.title)}" class="${c.status!=="reviewed"?"notreviewed":selectedStudies.has(c.id)?"entrant":""}"></a>`).join(""))}</div>`).join("")}</div>`+hint("Одна отметка открывает исследование. Линии включают диагностику и теорию. Номер сам по себе ничего не говорит о качестве."),doc("SHORTLIST","Правила отбора"))}
 ${panel("Что проверяли заново",`<div class="grid">${[
 ["012","Штраф длины","Отделить изменение траектории от калибровки и сжатия поправок."],
 ["131","Геометрия условий","Сопоставить парный метод с осевым контролем при одинаковой обработке."],
 ["198","Уточнение пути","Вернуть контроль без уточнения, которого нет в переносе 203."],
 ["262","Возобновление роста","Разделить пропуск уровня, стягивание и таблицы совпадений."]].map(([i,h,s])=>`<div class="tile"><span class="overline">${i}</span><h3>${h}</h3><p>${s}</p><a href="#graph/${i}">Посмотреть связи →</a></div>`).join("")}</div>`,doc("AUDIT","Обзор архива"))}`;
}
function overviewPairs(){
 const rows=available.flatMap(k=>{
 const dec=db.decisions[k];
 const method=k==="D"?choice.budget:k==="S"?dec?.u:dec?.winner;
 const refs=k==="S"?[dec?.c]:[...db.rule.H.primary,...(k==="H"?[db.decisions.S?.c||choice.budget]:[])];
 return sets[k].pairs.filter(r=>r.mode==="budget"&&r.candidate===method&&refs.includes(r.reference)).map(r=>[
 k,esc(method),esc(r.reference),diff(r.mean),ci(r),delta(r.upper),wtl(r),num(r.p95_ratio,3),r.failures
 ]);
 });
 return rows.length?panel("Сопоставление в бюджете B",tbl(["Этап","Кандидат","Контроль","Δ","95% для Δ","Верхняя граница","В / Н / П","p95, раз","Отказы"],rows)+
 hint("D даёт описательную оценку после отбора. S проверяет замену только при различии процедур. На H односторонняя граница учитывает три библиотеки. В / Н / П — число побед, ничьих и поражений по семействам.")):"";
}
function cardBody(c){
 const details=[["Механизм","mechanism"],["Проверка","design"],["Результат","result"],["Ограничение","limit"],["Решение","decision"],["Запуск","api"],["Пробел","missing"]];
 return `<article>${row(tag(c.id)+tag(c.family)+tag(status[c.status],c.status==="reviewed"?"ok":"fail")+`<a class="spacer" href="#graph/${c.id}">Связи ↗</a>`)}
 <h2>${esc(c.title)}</h2>${hint(esc(c.role)+" · Архив · "+c.evidence_id)}
 ${details.filter(([,k])=>c[k]).map(([s,k])=>`<div class="body"><b>${s}</b><div class="${k==="api"?"mono":""}">${esc(c[k])}</div></div>`).join("")}
 <details><summary>Процедуры и источники</summary><p>${esc(c.methods.join(" · ")||"Не определены")}</p>${hint(esc(c.sources.join(", ")||"Не указаны"))}</details>
 <details open><summary>Первичные материалы · ${c.refs.length}</summary>${c.refs.map(evidence).join(" ")}</details>
 ${row(`<a href="catalog.html#s${c.id}">Каталог</a>`+(c.commit?`<a href="https://github.com/AdamCage/BoostPaths/commit/${c.commit}">Коммит ${c.commit.slice(0,8)}</a>`:"")+(c.release?`<a href="https://github.com/AdamCage/BoostPaths/releases/tag/${url(c.release)}">${esc(c.release)}</a>`:""))}</article>`;
}
function filterHistory(key){
 const p=prefs,ls=cards.filter(c=>(!p.status||p.status===c.status)&&(!p.family||p.family===c.family)&&(!p.era||+p.era===phase(c))&&(!p.q||JSON.stringify(c).toLocaleLowerCase().includes(p.q.toLocaleLowerCase().trim())));
 const selected=ls.find(c=>c.id===key)||ls[0];
 $("counter").textContent=`${ls.length} / ${cards.length}`;
 $("cards").innerHTML=ls.map(c=>`<button data-action="pick" data-value="${c.id}" class="${c===selected?"on":""}"><small>${c.id} · ${esc(c.family)}</small>${esc(c.title)}</button>`).join("")||"Нет совпадений";
 $("card").innerHTML=selected?cardBody(selected):note("Измените запрос или сбросьте фильтры.");
 const active=$("cards").querySelector(".on");if(active)$("cards").scrollTop=active.offsetTop-$("cards").offsetTop;
}
function registry(){
 return heading("Исторический срез","Реестр исследований","Ищите по номеру, методу, названию источника или фрагменту вывода. Статус отражает полноту разбора.")+
 bar(label("Поиск",`<input id="q" type="search" value="${esc(prefs.q)}" placeholder="Например, AdaptiveTableBoost">`,"grow")+
 select("family",{"":"Все линии",...byLabel([...families].sort(),{})},prefs.family,"Семейство")+
 select("era",{"":"Все",...Object.fromEntries(phases.map((_,i)=>[i,phaseName(i)]))},prefs.era,"Период")+
 select("status",{"":"Любой",...status},prefs.status,"Статус")+btn("reset","Сброс")+`<output id="counter"></output>`)+
 '<div class="split"><div id="cards" class="list"></div><div id="card"></div></div>';
}
function graph(id){
 const hub=card[id]||card["131"], active=hub.family;
 const universe=links.filter(l=>!prefs.relation||prefs.relation===l.kind);
 const relevant=universe.filter(l=>card[l.from].family===active||card[l.to].family===active);
 const grouped=unique(relevant.flatMap(l=>[card[l.from].family,card[l.to].family])).filter(f=>f!==active);
 const names=families.filter(f=>f===active||grouped.includes(f));
 const idx=Object.keys(types), color=k=>hues[idx.indexOf(k)];
 const legend=`<div class="legend">${idx.map(k=>swatch(color(k),types[k]+" · "+links.filter(l=>l.kind===k).length)).join("")}</div>`;
 const near=universe.filter(l=>[l.from,l.to].includes(hub.id));
 const edges=ls=>tbl(["Работа → опора","Связь","Свидетельство","Подтверждённое использование кода"],ls.map(l=>{
   const code=db.code[l.from+"/"+l.to];
   const proof=["contradicts","replaces"].includes(l.kind)?`research/${l.from}.md:${db.conflict[l.from]}`:card[l.from].refs[0];
   return [`${linkCard(l.from)} → ${linkCard(l.to)}`,swatch(color(l.kind),types[l.kind]),evidence(proof),code?evidence("src/boostpaths/"+code):"—"];
 }));
 function draw(grp){
   const key=i=>grp?card[i].family:i,focus=key(hub.id),ls=grp?relevant:near;
   const side=left=>unique(ls.filter(l=>key(left?l.to:l.from)===focus).map(l=>key(left?l.from:l.to))).filter(v=>v!==focus);
   const lhs=side(true),rhs=side(false), h=Math.max(2,lhs.length,rhs.length)*58+62,cy=(h+36)/2;
   let nodes="",arcs="";
   function node(key,x,y,selected){
     const study=grp?cards.find(c=>c.family===key):card[key],next=selected?`#history/${hub.id}`:`#graph/${study.id}`;
     const text=grp?key:key+" · "+study.family;
     nodes+=`<a href="${next}" class="${selected?"sel":""}"><title>${esc(study.title)}</title><rect x="${x}" y="${y-20}" width="246" height="40" rx="6"/><text x="${x+123}" y="${y+5}" text-anchor="middle" font-weight="600">${esc(text.length>31?text.slice(0,29)+"…":text)}</text></a>`;
   }
   function connect(side,left){
     side.forEach((v,i)=>{
       const y=cy+(i-(side.length-1)/2)*58;
       node(v,left?12:702,y,false);
       const family=ls.filter(l=>key(left?l.from:l.to)===v&&key(left?l.to:l.from)===focus);
       const kinds=unique(family.map(l=>l.kind));
       kinds.forEach((kind,j)=>{
         const off=(j-(kinds.length-1)/2)*5;
         const x=left?258:603,X=left?357:702,Y=(left?cy:y)+off;
         arcs+=`<path d="M${x} ${(left?y:cy)+off} C${x+48} ${(left?y:cy)+off} ${X-48} ${Y} ${X-7} ${Y}" stroke="${color(kind)}" fill="none" stroke-width="1.7" marker-end="url(#${grp?'a':'b'}${kind})"><title>${esc(types[kind])} · ${family.filter(e=>e.kind===kind).length}</title></path>`;
       });
     });
   }
   node(focus,357,cy,true);connect(lhs,true);connect(rhs,false);
   return `<div class="graph" tabindex="0"><svg viewBox="0 0 960 ${h}" class="chart" role="group" aria-label="Связи с предшественниками"><defs>${idx.map(k=>`<marker id="${grp?'a':'b'}${k}" markerWidth="5" markerHeight="5" refX="1" refY="2.5" orient="auto"><path d="M0 0 L5 2.5 L0 5Z" fill="${color(k)}"/></marker>`).join("")}</defs>${["Опираются на выбранное","В фокусе","Источники"].map((s,i)=>`<text x="${135+345*i}" y="25" text-anchor="middle">${s}</text>`).join("")}${arcs}${nodes}</svg></div>`;
 }
 return heading("Исторический срез","Генеалогия методов","Стрелка идёт от исследования к его опоре. Выберите линию, затем конкретную работу. Щелчок по центральному узлу открывает карточку.")+
 bar(select("hub",Object.fromEntries(families.map(f=>[cards.find(c=>c.family===f).id,f])),cards.find(c=>c.family===active).id,"Линия")+
 select("study",Object.fromEntries(cards.filter(c=>c.family===active).map(c=>[c.id,`${c.id} · ${c.title}`])),hub.id,"Исследование")+
 select("relation",{"":"Все типы",...types},prefs.relation,"Ребро"))+legend+
 panel(`Линия · ${esc(active)}`,draw(true)+hint(`Внешних линий в этом представлении ${names.length-1}. Внутренние связи показаны ниже. Параллельные ребра одного вида объединены.`)+
 row(cards.filter(c=>c.family===active).map(c=>`<a class="action ${c===hub?"filled":""}" href="#graph/${c.id}" title="${esc(c.title)}">${c.id}</a>`).join("")),
 doc("LINEAGE","Как читать граф"))+
 panel(`${hub.id} · ${esc(hub.title)}`,`<p>${esc(hub.mechanism)}</p>`+draw(false)+edges(near)+hint("Отметка кода подтверждает конкретный импорт или наследование класса. Прочерк означает отсутствие отдельной отметки. Все первичные материалы открываются через номер.")+
 `<details><summary>Все рёбра линии · ${relevant.length}</summary>${edges(relevant)}</details>`,linkCard(hub.id))+
 panel("Линии по первому появлению",`<div class="era-grid">${phases.map(([,text],i)=>`<div class="era"><small>${phaseName(i)}</small><h3>${text}</h3>${families.map(f=>{
 const all=cards.filter(c=>c.family===f);return phase(all[0])===i?`<button data-action="graph" data-value="${all[0].id}" class="fam${grouped.includes(f)?" related":""}" aria-pressed="${active===f}">${esc(f)} · ${all.length}</button>`:"";
 }).join("")}</div>`).join("")}</div>`+hint("Число рядом с названием показывает количество позиций. Выделены соседние линии с выбранным типом связи."),csv("lineage"));
}
function initialPanel(name){
 const s=sets[name],p=prefs;
 if(!s)return null;
 const ab=!official.includes(name);
 const key=ab?"abmode":"mode",rk=ab?"abref":"ref",all=unique(s.ranking.map(r=>r.mode));
 if(!all.includes(p[key]))p[key]=all.includes("budget")?"budget":all[0];
 const mode=p[key],rank=s.ranking.filter(r=>r.mode===mode),names=rank.map(r=>r.method);
 const initial={factorial:"A",trajectory:"standard_cal",interactions:"axis-local",tree_controls:"shared248_cal",S:db.decisions.S?.c};
 const primary=name==="S"?db.decisions.S?.u:name==="H"?db.decisions.H?.winner:choice.budget;
 if(p.lastPanel!==name){
   p.lastPanel=name;
   p.focus=primary;
   p[rk]=initial[name]||"catboost";
 }
 if(!names.includes(p[rk]))p[rk]=[initial[name],"catboost",db.decisions.S?.c,names[0]].find(x=>names.includes(x));
 const ref=p[rk];
 if(!names.includes(p.focus)||p.focus===ref)p.focus=[primary,choice.budget,...names].find(m=>names.includes(m)&&m!==ref)||ref;
 const focus=p.focus,pairs=s.pairs.filter(r=>r.mode===mode&&r.reference===ref),target=pairs.find(r=>r.candidate===focus);
 const control=rank.find(r=>r.method===ref);
 const values=(rows,field)=>Object.fromEntries(rows.map(r=>[r[field],r]));
 const toolbar=bar(select(ab?"ab":"panel",byLabel(ab?extra:available,runs),name,ab?"Опыт":"Панель")+
 select(key,byLabel(all,modes),mode,"Режим")+select(rk,byLabel([...names].sort(),{}),ref,"Контроль")+
 select("focus",byLabel(names.filter(m=>m!==ref).sort(),{}),focus,"Кандидат"));
 return {s,name,ab,key,rk,mode,rank,names,ref,focus,pairs,target,control,toolbar,lookup:values(pairs,"candidate")};
}
const ci=r=>have(r?.low)&&have(r?.high)?`${delta(r.low)} … ${delta(r.high)}`:"—";
const wtl=r=>r?`${r.wins} / ${r.ties} / ${r.losses}`:"—";
const failure=r=>r.failures?tag(`${r.failures} / ${r.folds}`,"fail"):`0 / ${r.folds}`;
const stat=(title,val,sub)=>`<div class="tile"><span class="overline">${title}</span><b class="value">${val}</b>${hint(sub)}</div>`;
function spotlight(d){
 const {target:r,rank,focus,ref,mode}=d;
 if(!r)return note("Для этого режима парной разности нет. Тождественные процедуры не сравниваются.");
 const a=rank.find(v=>v.method===focus);
 const study=focus==="local-4"||focus==="local-4-fixed"?"254":focus.match(/(\d{3})(?:-fixed)?$/)?.[1];
 const archive=study&&card[study]?linkCard(study):"";
 return `<div class="head"><h2>${esc(focus)} − ${esc(ref)}</h2>${row(archive+tag(modes[mode]||mode)+(r.failures||r.reference_failures?tag("Включён резерв","fail"):""))}</div><div class="grid">`+
 stat("Средняя Δ",diff(r.mean),`Медиана ${delta(r.median)} · ${r.families} семей`)+
 stat("Победы / ничьи / поражения",wtl(r),`Двусторонний p знаков ${num(r.sign_p,4)}`)+
 stat("Верхняя граница",delta(r.upper),`Односторонняя ${num(100*r.upper_level,2)}%. Двусторонний 95% интервал ${ci(r)}`)+
 stat("p95 · отношение",have(r.p95_ratio)?num(r.p95_ratio,3)+"×":"—",`Верхняя граница ${num(r.p95_upper,3)} · отказы ${a.failures} из ${a.folds}`)+
 `</div>${hint(`Худшая семья ${esc(r.worst_family)} (${delta(r.worst)}). Худшая задача ${esc(r.worst_task)} (${delta(r.worst_task_delta)}). Средняя по задачам без объединения ${delta(r.mean_task)}.`)}`;
}
function ranking(d){
 const {s,name,rank,ref,focus,mode,lookup}=d,p=prefs;
 const columns=["method","loss","mean","median","rank","cpu","p95","peak_rss","failures"];
 const rows=rank.map(r=>({...r,mean:lookup[r.method]?.mean??0,median:lookup[r.method]?.median??0}));
 const titles=["Метод","Log Loss","Δ средняя","Δ медиана","Ранг","CPU, с","p95, мс","Пик, МиБ","Отказы"];
 rows.sort((a,b)=>{
 const x=a[p.order],y=b[p.order],mul=p.sort?-1:1;
 return p.order==="method"?x.localeCompare(y)*mul:!have(x)?1:!have(y)?-1:(x-y)*mul;
 });
 const heads=columns.map((k,i)=>btn("sort",titles[i]+(p.order===k?p.sort?" ↓":" ↑":""),k));
 heads.splice(3,0,"95% для Δ");heads.splice(5,0,"В / Н / П");
 return panel("Сравнение процедур",hint("Отрицательная Δ означает меньшую потерю. Нажмите название для разбора пары, заголовок — для сортировки. Ранг усреднён по семьям, CPU указан на один фолд с теми же весами.")+
 tbl(heads,rows.map(r=>{
 const z=lookup[r.method];
 return `<tr class="${r.method===focus?"focus":""}">${[
 r.method===ref?tag(esc(r.method)+" · контроль"):btn("focus",r.method,r.method),
 num(r.loss,6),z?diff(z.mean):"—",z?ci(z):"—",z?diff(z.median):"—",wtl(z),num(r.rank,2),num(r.cpu,3),num(r.p95,4),num(r.peak_rss,1),failure(r)
 ].map(v=>`<td>${v}</td>`).join("")}</tr>`;
 }))+
 `<details><summary>Вторичные показатели, расход и общие успешные фолды</summary>${tbl(["Метод","ROC AUC","AP","Brier","ECE","Хвост","CPU всего, с","Время всего, с","Общие фолды","Общая потеря"],rows.map(r=>{
 const c=s.coverage.find(v=>v.mode===mode&&v.method===r.method);
 return [esc(r.method),...["auc","ap","brier","ece","tail"].map(k=>num(r[k])),num(r.total_cpu,2),num(r.total_wall,2),c?.common_folds??"—",num(c?.common_loss,6)];
 }))}${hint("При одном классе AUC и AP не определены. Общие фолды учитывают только одновременный успех всех процедур. Расход перекрывающихся режимов не суммируется.")}</details>`,
 row(csv(`${name}/ranking`,"Рейтинг")+csv(`${name}/pairs`,"Пары")));
}
function matrix(d){
 const {s,name,rank,mode,ref}=d,p=prefs,t=p.unit==="tasks"?"task":"family";
 const all=s[p.unit],mt=all.filter(r=>r.mode===mode),keys=unique(all.map(r=>r[t])).sort();
 const methods=unique([...rank.map(x=>x.method),...all.map(r=>r.method)]);
 const lookup=new Map(mt.map(r=>[r.method+"|"+r[t],r])),get=(a,b)=>lookup.get(a+"|"+b);
 local=[];
 const cells=methods.map(m=>[esc(m),...keys.map(k=>{
 const r=get(m,k),control=get(ref,k);
 if(!r||!control){
   const supported=mt.some(v=>v[t]===k)&&rank.some(v=>v.method===m);
   return `<td class="na" title="${supported?"Нет значения":"Вне состава режима"}">${supported?"нет":"н/п"}</td>`;
 }
 const v=r.loss-control.loss,failed=r.failures>0||control.failures>0,anchor=m===ref;
 const background=sign(v)<0?"9,131,109":"200,81,39";
 const color=anchor||failed||!sign(v)?"":`background:rgba(${background},${Math.min(.38,.075+Math.sqrt(Math.abs(v)) * 1.65)})`;
 const status=failed?"Отказ и резерв":anchor?"Контроль":sign(v)<0?"Выигрыш":sign(v)>0?"Проигрыш":"Ничья";
 const text=p.metric==="loss"||anchor?num(r.loss,4):sign(v)===0?"=":Math.abs(v)<.00005?(v<0?"−ε":"+ε"):delta(v,4);
 const title=`${k} · ${m} · ${status}. Log Loss ${num(r.loss,7)}, контроль ${num(control.loss,7)}, Δ ${delta(v,7)}`;
 const i=local.push({r,k,m,title,mode,s,t,ref})-1;
 return `<td class="cell ${failed?"failed":anchor?"anchor":""}" style="${color}" tabindex="0" role="button" aria-label="${esc(title)}" title="${esc(title)}" data-action="cell" data-value="${i}">${failed?"! ":""}${text}</td>`;
 })]);
 return panel("Метод × источник",bar(select("unit",{tasks:"Задачи",families:"Семьи"},p.unit,"Столбцы")+
 select("metric",{delta:"Разность к контролю",loss:"Log Loss"},p.metric,"Значения"))+
 `<div class="legend">${swatch("#b9e2d9","Выигрыш −")}${swatch("#f4c9b9","Проигрыш +")}${swatch("#ffe7ae","! Отказ, резерв в зачёте")}${swatch("#eef1f3","н/п Вне режима")}<span>нет · пропуск</span><span>= · ничья</span><span>±ε · меньше половины шага округления</span></div>`+
 hint("Интенсивность показывает величину разности. В строке контроля указана собственная потеря. Нажмите ячейку, чтобы увидеть исходные фолды.")+
 `<div id="foldinfo" aria-live="polite"></div><div class="scroller" tabindex="0"><table class="heat"><thead><tr><th>Метод</th>${keys.map(k=>`<th>${esc(k)}</th>`).join("")}</tr></thead><tbody>${cells.map(([k,...a])=>`<tr><td>${k}</td>${a.join("")}</tr>`).join("")}</tbody></table></div>`,
 row(csv(`${name}/${p.unit}`,p.unit==="tasks"?"Задачи":"Семьи")+csv(`${name}/folds`,"Фолды")));
}
function showFold(i){
 const {r,k,m,title,mode,s,t,ref}=local[i];
 const ts=s.tasks.filter(a=>a.mode===mode&&a.method===m&&a[t]===k).map(a=>a.task);
 const rows=s.folds.filter(a=>a.mode===mode&&(a.method===m||a.method===ref)&&ts.includes(a.task));
 $("foldinfo").innerHTML=note(esc(title))+tbl(["Задача","Фолд","Метод","Статус","Log Loss","CPU, с","p95, мс"],rows.map(a=>[esc(a.task),a.fold,esc(a.method),a.status==="ok"?tag("Успех","ok"):tag(a.status,"fail"),num(a.loss,7),num(a.cpu,3),num(a.p95,4)]));
 $("foldinfo").scrollIntoView({block:"center"});
}
function slices(d){
 const {s,mode,ref,focus,name}=d;
 const sub=s.slices.filter(r=>r.mode===mode),keys=unique(sub.map(r=>r.slice));
 return panel("Срезы для выбранной пары",tbl(["Срез","Задачи","Семьи",esc(focus),esc(ref),"Δ","Отказы"],keys.map(k=>{
 const a=sub.find(r=>r.slice===k&&r.method===focus),b=sub.find(r=>r.slice===k&&r.method===ref);
 const name=k.replace("temporal","Время").replace("grouped","Группы").replace("categorical","Категории");
 return [esc(name),a.tasks,a.families,num(a.loss,6),num(b.loss,6),a&&b&&focus!==ref?diff(a.loss-b.loss):"—",a.failures];
 }))+hint("p — число исходных полей. 1 у бинарного флага означает наличие условия. Вес каждой семьи пересчитан внутри среза."),csv(`${name}/slices`,"Срезы"));
}
const noData=()=>note("Этап ещё не включён в эту версию отчёта. Результаты архивных исследований доступны в реестре и в разделе устойчивости.");
function compare(){
 const d=initialPanel(prefs.panel);
 return heading("Новые оценки","Турнир процедур","В каждом режиме и на каждой панели свой состав методов. Числа учитывают резервный прогноз при отказе. Победы считаются по семействам.")+
 (!d?noData():d.toolbar+note(d.name==="D"?"Разведочная панель. Обе границы и все сравнения на D описательны.":"Односторонняя граница с поправкой Бонферрони относится только к заранее указанным сравнениям. Переключение контроля не создаёт новых подтверждений.")+
 panel("Выбранная пара",spotlight(d))+ranking(d)+matrix(d)+slices(d));
}
const planCost=["short","budget","long"],colors=["#056c60","#b74b26","#4868bf","#8864ad","#96620c","#2f4662"];
function curves(d){
 const {s,name,focus,ref}=d;
 const pts=s.ranking.filter(r=>planCost.includes(r.mode)&&have(r.cpu)&&have(r.loss));
 const show=unique([focus,ref,"catboost","lightgbm","xgboost",choice.budget]).filter(m=>pts.some(r=>r.method===m));
 const names=prefs.allCosts?unique([...show,...pts.map(r=>r.method)]):show;
 const use=pts.filter(p=>names.includes(p.method));
 if(!use.length)return note("Для этого набора нет наблюдений на бюджетной сетке.");
 const min=Math.min(...use.map(r=>r.loss)),max=Math.max(...use.map(r=>r.loss));
 const span=max-min||.002,lo=min-span*.1,hi=max+span*.1;
 const top=Math.max(...use.map(r=>r.cpu),.001)*1.1;
 const X=cost=>96+cost/top*826,Y=loss=>38+(loss-lo)/(hi-lo)*280;
 let svg=`<svg class="chart" viewBox="0 0 960 388" role="img" aria-label="Log Loss в зависимости от среднего CPU"><text x="12" y="19">Log Loss ↓</text><text x="475" y="380" text-anchor="middle">Средние секунды CPU на фолд →</text>`;
 for(let j=0;j<=5;j++){
 const y=lo+(hi-lo)*j/5,x=top*j/5;
 svg+=`<path d="M96 ${Y(y)}H922 M${X(x)} 38V318" stroke="#dee6e8" fill="none"/><text x="84" text-anchor="end" y="${Y(y)+4}">${num(y,5)}</text><text x="${X(x)}" y="343" text-anchor="middle">${num(x,2)}</text>`;
 }
 names.forEach((m,j)=>{
 const paint=colors[j%colors.length],a=planCost.map(k=>pts.find(r=>r.method===m&&r.mode===k));
 for(let k=0;k<3;k++){
 const r=a[k],prev=a[k-1];if(!r)continue;
 if(prev)svg+=`<path d="M${X(prev.cpu)} ${Y(prev.loss)} L${X(r.cpu)} ${Y(r.loss)}" stroke="${paint}" stroke-width="${j<2?2.7:1.55}" fill="none" ${r.failures||prev.failures?'stroke-dasharray="4 4"':""}/>`;
 const title=esc(`${m} · ${modes[r.mode]} · ${num(r.cpu,5)} с · ${num(r.loss,7)} · отказы ${r.failures}`);
 svg+=`<circle cx="${X(r.cpu)}" cy="${Y(r.loss)}" r="${k===1?6:4}" fill="${r.failures?"white":paint}" stroke="${paint}" stroke-width="2"><title>${title}</title></circle>`;
 }});
 const rows=names.flatMap(m=>planCost.map(k=>pts.find(r=>r.method===m&&r.mode===k)).filter(Boolean));
 return `<div class="legend">${names.map((m,i)=>swatch(colors[i%colors.length],m)).join("")}</div><div class="graph">${svg}</svg></div>`+
 hint("Крупный маркер — бюджет B. Незакрашенная точка включает отказ. Соединены только соседние измеренные бюджеты, между ними качество неизвестно. Время подготовки и настройки входит в CPU.")+
 tbl(["Процедура","Режим","Log Loss","CPU, с","Время, с","p95, мс","Отказы","Не доминируется"],rows.map(r=>[
 esc(r.method),modes[r.mode],num(r.loss,6),num(r.cpu,4),num(r.wall,4),num(r.p95,5),failure(r),[r.pareto_cpu?"CPU":"",r.pareto_p95?"p95":""].filter(Boolean).join(" · ")||"—"]));
}
function costs(){
 const d=initialPanel(prefs.panel);
 let page=heading("Цена процедуры","Качество и затраты","Бюджет ограничивает полный поиск. Измеренное время может превышать лимит из-за последней попытки. Пиковая память относится ко всему процессу.");
 if(!d)return page+noData();
 const {s,ref,name}=d;
 const frontier=s.frontier?.filter(r=>r.reference===ref)||[];
 page+=d.toolbar+panel("Потери при разных затратах",hint("Для кривых всегда используются 0,25B, B и 4B. Меню режима меняет таблицу процедур ниже.")+curves(d),btn("curves",prefs.allCosts?"Выбранные методы":"Все методы"));
 if(name==="D")page+=panel("Как меняется внутренний выбор",tbl(["Режим","Лидер C по правилу","Лучшая внутренняя потеря","Метод","Минимум среди всех","Метод"],
 [...planCost,"fixed"].map(mode=>{
 const rows=s.ranking.filter(r=>r.mode===mode&&!r.failures).sort((a,b)=>a.loss-b.loss);
 const best=rows.find(r=>cand.some(c=>c.id===r.method));
 return [modes[mode],esc(choice[mode]||"—"),num(best?.loss,6),esc(best?.method||"—"),num(rows[0]?.loss,6),esc(rows[0]?.method||"—")];
 }))+hint("Здесь показаны только полностью успешные процедуры. Единственный назначенный для выбора C режим — основной B."));
 if(frontier.length)page+=panel(`Цена при качестве ${esc(ref)}`,hint("Из успешных точек с покрытием основного режима показана самая дешёвая по CPU при потере не выше ориентира B с допуском ничьей. Сравнение описательное.")+
 tbl(["Претендент","Цель","Режим","Потеря","CPU, с","Отношение CPU"],frontier.map(r=>[esc(r.candidate),num(r.target,6),modes[r.mode]||"Не достигнуто",num(r.loss,6),num(r.cpu,4),num(r.cpu_ratio,3)])),csv(`${name}/frontier`,"Затраты"));
 return page+ranking(d);
}
const descriptions={factorial:"Одна реализация, все сочетания трёх механизмов. Стягивание с κ = 0,45 применяется только на двух путях глубины 8. Без таблиц калибровка оценивается заново.",
 trajectory:"Исторические штрафы пути в одном построителе. Сравнение raw и cal удерживает деревья. Версии noisy исследуют шум в разметке.",
 tree_controls:"Различаем общий и локальный пороги, собственный выбор правил и переоценку на фиксированных правилах. Отдельно проверяется близость числа узлов и CPU.",
 interactions:"На общих числовых входах различаем локальную генерацию, готовый пул и признаки global-FE. Контроли библиотек с формулами даны отдельно.",
 cohort_controls:"Сравнение на источниках с повторами. Отделяем взвешивание наблюдений от групповой поправки.",
 maxbias_control:"Проверка поправки максимума с прямым контролем.",
 catboost_guard:"Сопоставление CatBoost с отключёнными целевыми кодировками и штатной обработкой категорий.",
 field_refit:"Контроли построения и переоценки на совпадающих ролях."};
const cellsABC=[["A",0,0,0,"261/tree"],["B",1,0,0,"defer без таблиц"],["C",0,1,0,"shrink без таблиц"],["D",0,0,1,"261/strand"],["E",1,1,0,"262/bare"],["F",1,0,1,"262/defer"],["G",0,1,1,"262/shrink"],["H",1,1,1,"262/weave"]];
function factorial(d){
 const s=d?.s;
 let html=panel("Матрица 2 × 2 × 2",tbl(["Ячейка","Пропуск","Стягивание","Таблицы","Связь","Log Loss","CPU, с","Отказы"],cellsABC.map(([m,a,b,c,k])=>{
 const r=s?.ranking.find(v=>v.method===m);
 return [m,...[a,b,c].map(x=>x?tag("да","ok"):"нет"),k,num(r?.loss,6),num(r?.cpu,3),r?failure(r):"—"];
 }))+hint("Bare в 262 обучает деревья без таблиц. Bare в 265 только отключает их вклад при выдаче уже обученной модели."),doc("FACTORIAL","Протокол"));
 if(s?.contrasts)html+=panel("Эффекты и взаимодействия",tbl(["Контраст","Семьи","Средняя Δ","Медиана","95% для средней"],s.contrasts.map(r=>[esc(r.contrast),r.families,diff(r.mean),delta(r.median),ci(r)]))+hint("defer — пропуск, shrink — стягивание, tables — таблицы. Включено минус отключено с равными весами остальных осей. Для взаимодействий берутся последовательные разности."),csv("factorial/contrasts","Эффекты"));
 if(s?.growth)html+=panel("Структура и продолжение роста",tbl(["Ячейка","Узлы","Разрезы","Глубина","Доля возобновлений","Масса строк","CPU, с"],s.growth.map(r=>[esc(r.method),num(r.nodes,1),num(r.splits,1),num(r.row_depth,2),num(r.resumed_share),num(r.row_mass),num(r.cpu,3)])),csv("factorial/growth","Структура"));
 if(s?.ba_sensitivity)html+=panel("B против A",tbl(["Контраст","Подмножество","Фолды","Семьи","Средняя Δ","95% для средней"],s.ba_sensitivity.map(r=>[esc(r.contrast),esc(r.subset),r.folds,r.families,diff(r.mean),ci(r)]))+hint("close требует совпадения максимальной глубины и расхождения числа узлов до 5%. cpu_ok оставляет успешные процедуры. Основная панель сохраняет отказы."),csv("factorial/ba_sensitivity","Чувствительность"));
 return html;
}
function ablation(){
 const d=initialPanel(prefs.ab);
 return heading("Новые проверки механизмов","Абляции и контроли","Диагностика отделена от выбора лидера. Влияние компонента можно переносить только при сохранении его условий.")+
 (!d?noData()+factorial(null):d.toolbar+note(esc(descriptions[d.name]||"Дополнительная проверка на D."))+
 (d.name==="factorial"?factorial(d):"")+panel("Выбранная пара",spotlight(d))+ranking(d)+matrix(d));
}
function changes(){
 const d=initialPanel(prefs.panel);
 let page=heading("Смена вывода","Устойчивость сравнения","Медиана, частота побед и средняя разность отвечают на разные вопросы. Удаление семей показывает чувствительность и не меняет основную панель.");
 if(d){
 const {pairs,mode,ref,s}=d;
 const reasons=r=>{
 const flags=[];
 if(sign(r.mean)*sign(r.median)<0)flags.push("средняя и медиана");
 if(sign(r.mean)*Math.sign(r.losses-r.wins)<0)flags.push("частота");
 for(const k of [1,2])if([r[`without${k}_low`],r[`without${k}_high`]].some(v=>sign(r.mean)*sign(v)<0))flags.push("−"+k+" сем.");
 if(planCost.includes(mode)&&s.pairs.some(q=>q.reference===ref&&q.candidate===r.candidate&&planCost.includes(q.mode)&&sign(q.mean)*sign(r.mean)<0))flags.push("бюджет");
 return flags;
 };
 page+=d.toolbar+panel("Где меняется знак",tbl(["Кандидат","Δ","Медиана","В / Н / П","После одной","После двух","Смена знака"],pairs.map(r=>[esc(r.candidate),diff(r.mean),diff(r.median),wtl(r),`${delta(r.without1_low)} … ${delta(r.without1_high)}`,`${delta(r.without2_low)} … ${delta(r.without2_high)}`,reasons(r).map(x=>tag(x,"fail")).join(" ")||"—"])),csv(`${d.name}/pairs`,"Все пары"));
 if(d.target){
 const r=d.target;
 page+=panel(`Уязвимые сравнения · ${esc(d.focus)} − ${esc(ref)}`,tbl(["Сколько исключено","Минимум Δ","Исключены","Максимум Δ","Исключены"],[1,2].map(k=>[k,diff(r[`without${k}_low`]),esc(r[`without${k}_low_omit`]),diff(r[`without${k}_high`]),esc(r[`without${k}_high_omit`])]))+hint("Для экстремумов достаточно удалить одну или две наибольшие либо наименьшие разности. Это точные пределы для всех таких исключений."));
 }
 }
 const ids=unique(db.historical.map(r=>r.study)),rows=db.historical.filter(r=>!prefs.historyStudy||prefs.historyStudy===r.study);
 return page+panel("Архив · независимый пересчёт",hint("Одна строка — одна архивная пара в конкретном исследовании. Единица пересчёта здесь задача, включая родственные источники. Сравнение между строками не образует рейтинг.")+
 bar(select("historyStudy",{"":"Все исследования",...byLabel(ids,{})},prefs.historyStudy,"Архив"))+
 tbl(["Работа","Сравнение","Режим","Задачи","Δ средняя","Медиана","В / Н / П","Без одной","Худшая"],rows.map(r=>[
 linkCard(r.study),`${esc(r.candidate)} − ${esc(r.reference)}`,esc(r.rule||"—"),r.tasks,diff(r.mean),diff(r.median),wtl(r),`${delta(r.without1_min)} … ${delta(r.without1_max)}`,esc(r.worst)])),
 row(doc("reviews/challenge","Методика")+csv("../../../research/consolidation/reviews/challenge","Архив")))+
 panel("Когда повторная проверка противоречит исходной",links.filter(l=>l.kind==="contradicts").map(l=>`<details><summary>${l.to} → ${l.from} · ${esc(card[l.from].title)}</summary><p>${linkCard(l.to)} ${esc(card[l.to].result)}</p><p>${linkCard(l.from)} ${esc(card[l.from].result)}</p>${hint(esc(card[l.from].limit))}<a href="#graph/${l.from}">Проверить связи</a></details>`).join(""));
}
function files(){
 const k=db.rule;
 return heading("Воспроизводимость","Таблицы и методика","Отчёт работает без сети. Ссылки на таблицы и протоколы используют соседние файлы репозитория. Точные ссылки на исторический код открывают GitHub.")+
 panel("Исторический срез",row(db.archive.map(x=>csv(x)).join(""))+row(`<a href="studies.jsonl">Полные карточки JSONL</a><a href="catalog.html">Каталог</a>${csv("../../../research/consolidation/reviews/challenge","Повторный расчёт")}`))+
 panel("Новые оценки",Object.entries(sets).map(([name,s])=>`<div><h3>${esc(runs[name]||name)}</h3>${row(Object.keys(s.tables).map(k=>csv(`${name}/${k}`,k)).join(""),"section")}</div>`).join("")||noData())+
 panel("Параметры расчёта",`<p>Среднее по фолдам внутри задачи, по задачам внутри семьи, затем по семьям. Ничья при |Δ| ≤ ${k.tie}. Парный bootstrap целых семейств, ${k.resamples.toLocaleString("ru")} выборок, seed ${k.seed}.</p>
 <p>На D к выбору допускаются только прошедшие полный режим без отказов внутренние методы. В пределах ${num(k.D.within,4)} от лучшей потери приоритет дают меньшей p95, затем памяти и числу моделей.</p>
 <p>На S для замены требуется средняя Δ ≤ ${delta(k.S.loss_max,4)} при верхней границе ниже нуля или верхняя граница Δ меньше ${delta(k.S.efficiency_loss_upper_exclusive,4)} при верхней границе отношения p95 ≤ ${num(k.S.p95_ratio_upper,2)}. Максимальная регрессия семьи ${num(k.S.max_family_regression,3)}. Допустимо отказов ${k.S.max_failures}.</p>
 <p>На H проверяется качество против каждой из библиотек ${esc(k.H.primary.join(", "))}. Первичны только зарегистрированные сравнения. Поправка Бонферрони на ${k.H.bonferroni} проверки. Без достаточной мощности вывод остаётся описательным.</p>`+
 row(`<a href="../../../research/consolidation/decision_rule.yaml">Численные правила</a><a href="../../../research/consolidation/candidates.json">Настройки</a>`))+
 panel("Документы",row(db.docs.map(k=>doc(k)).join("")))+
 panel("Участники и технические контроли",tbl(["Ключ","Назначение","Допуск к выбору C","Число моделей","Реализация"],db.candidates.map(c=>[esc(c.id),esc(c.group),c.eligible?"Да":"Нет",esc(c.models),esc(c.source)])));
}
function render(toTop=false){
 const [key,id]=location.hash.slice(1).split("/");
 page=Object.hasOwn(nav,key)?key:"overview";
 if(page==="compare"&&available.includes(id))prefs.panel=id;
 current=Object.hasOwn(card,id)?id:null;
 $("nav").innerHTML=Object.entries(nav).map(([k,s])=>`<a href="#${k}" ${k===page?'aria-current="page"':""}>${s}</a>`).join("");
 $("root").innerHTML=({overview:abstract,history:registry,graph:()=>graph(current),compare,cost:costs,ablation,changes,files})[page]();
 if(page==="history")filterHistory(current);
 if(page==="graph")document.querySelectorAll(".graph").forEach(g=>{g.scrollLeft=(g.scrollWidth-g.clientWidth)/2;});
 document.title=nav[page]+" · BoostPaths";
 if(toTop){window.scrollTo(0,0);$("nav").querySelector("[aria-current]").scrollIntoView({block:"nearest",inline:"nearest"});}
}
function pickPage(h){
 if(location.hash===h)render(true);else location.hash=h;
}
document.addEventListener("change",e=>{
 const k=e.target.dataset.change,v=e.target.value;
 if(!k)return;
 if(k==="hub"||k==="study"){pickPage("#graph/"+v);return;}
 if(k==="panel"&&page==="compare")history.replaceState(null,"","#compare");
 prefs[k]=v;
 if(k==="ab")prefs.abref="";
 if(k==="status"||k==="family"||k==="era")filterHistory();else render();
});
document.addEventListener("input",e=>{if(e.target.id==="q"){prefs.q=e.target.value;filterHistory();}});
document.addEventListener("keydown",e=>{if(["Enter"," "].includes(e.key)&&e.target.classList.contains("cell")){e.preventDefault();e.target.click();}});
document.addEventListener("click",e=>{
 const item=e.target.closest("[data-action]");if(!item)return;
 const {action:a,value:v}=item.dataset;
 if(a==="pick"){
   history.replaceState(null,"","#history/"+v);current=v;filterHistory(v);
   if(innerWidth<710)$("card").scrollIntoView({block:"center"});return;
 }
 if(a==="cell"){showFold(+v);return;}
 if(a==="graph"){pickPage("#graph/"+v);return;}
 if(a==="focus")prefs.focus=v;
 if(a==="sort"){prefs.sort=prefs.order===v?!prefs.sort:false;prefs.order=v;}
 if(a==="reset"){prefs.family=prefs.era=prefs.status=prefs.q="";history.replaceState(null,"","#history");}
 if(a==="curves")prefs.allCosts=!prefs.allCosts;
 render();
});
function openPage(){
 if(location.hash.startsWith("#history/"))prefs.q=prefs.era=prefs.family=prefs.status="";
 render(true);
}
$("revision").href=git.replace("/blob/","/tree/");$("revision").textContent=db.snapshot.slice(0,8);
window.addEventListener("hashchange",openPage);
openPage();
