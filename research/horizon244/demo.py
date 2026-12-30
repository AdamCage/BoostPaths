"""Offline explorer for the two fixed horizons. Build only from complete journals."""
import argparse
import json
from math import isfinite
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "244/Horizon.html"
MODELS = ("canopy", "axis", "corner", "free", "catboost", "lightgbm", "xgboost")
TASKS = {"year": (243011, 243029), "sgemm": (243011, 243029), "cook": (243011, 243029),
         "jannis": tuple(range(239011, 239021))}
CAPS = (384, 1536)
FIELDS = ("logloss", "brier", "auc")


def _read(path):
    rows = {}
    with path.open(encoding="utf-8") as file:
        for line in file:
            r = json.loads(line)
            key = r["task"], r["seed"], r["model"]
            if key in rows:
                raise ValueError(("Duplicate fit", key))
            rows[key] = r
    keys = {(t, s, m) for t, seeds in TASKS.items() for s in seeds for m in MODELS}
    if rows.keys() != keys:
        raise ValueError(("Different task grid", path.name))
    return rows


def _path(row, cap):
    d = row["details"]
    index, = d["indices"]
    steps, = d["rounds"]
    trials = d["trials"]
    if not trials or index != min(range(len(trials)), key=lambda i: trials[i]["loss"]):
        raise ValueError("Unexpected validation winner")
    for trial in trials:
        curve = trial["curve"]
        if (not 0 < len(curve) == trial["evaluated"] <= cap
                or not all(isfinite(x) and x >= 0. for x in curve)
                or min(curve) != trial["loss"] or curve.index(trial["loss"])+1 != trial["rounds"]):
            raise ValueError("Inconsistent validation curve")
    if steps != trials[index]["rounds"] or not all(isfinite(row[k]) for k in FIELDS):
        raise ValueError("Inconsistent refit record")
    return dict(pick=index, steps=steps, **{k: row[k] for k in FIELDS})


def _compare(short, long):
    """The short curve is a prefix. Store each long validation curve once."""
    runs = [_path(row, cap) for row, cap in zip((short, long), CAPS)]
    old, new = (row["details"]["trials"] for row in (short, long))
    curves = []
    for a, b in zip(old, new, strict=True):
        n = len(a["curve"])
        if a["curve"] != b["curve"][:n] or n != min(CAPS[0], len(b["curve"])):
            raise ValueError("The validation prefixes disagree")
        options = [dict(t["params"]) for t in (a, b)]
        for opts, cap in zip(options, CAPS):
            if opts.pop("n_estimators", cap) != cap:
                raise ValueError("Unexpected search horizon")
        if options[0] != options[1]:
            raise ValueError("Different hyperparameters")
        curves.append(dict(params=options[0], curve=b["curve"]))
    return dict(runs=runs, trials=curves)


def _collect(short, long):
    panel = {}
    trial_count = 0
    for task, seeds in TASKS.items():
        cuts = []
        for seed in seeds:
            meta = short[task, seed, "canopy"]["meta"]
            methods = {}
            for m in MODELS:
                key = task, seed, m
                if short[key]["meta"] != meta or long[key]["meta"] != meta:
                    raise ValueError(("Changed split", key))
                methods[m] = _compare(short[key], long[key])
                trial_count += len(methods[m]["trials"])
            cuts.append(dict(seed=seed, n=meta["n_inner"], v=meta["n_valid"], test=meta["n_test"],
                             p=meta["features"], block=meta.get("test_block"),
                             valid=meta.get("valid_block"), models=methods))
        panel[task] = cuts
    if trial_count != 293:
        raise ValueError(("Changed search size", trial_count))
    return panel


def _page(panel):
    # No external scripts, fonts, styles, data paths or HTTP requests.
    encoded = json.dumps(panel, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    return PAGE.replace("__PANEL__", encoded.replace("<", r"\u003c")).encode()


def render() -> bytes:
    return _page(_collect(*(_read(RESULTS / str(k) / "runs.jsonl") for k in (243, 244))))


PAGE = r"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light">
<title>Горизонт обучения · CanopyBoost 243—244</title>
<style>
:root{--ink:#172a3d;--quiet:#52667c;--sub:#6a7c8b;--stroke:#dbe3eb;--blue:#2456bc;--tint:#edf3ff;--better:#006d59;--worse:#ac4121;--old:#a45419}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:#f2f5f8;font:14px/1.45 "Segoe UI",Arial,sans-serif;font-variant-numeric:tabular-nums}
main,header>div{max-width:1460px;margin:auto;padding:0 clamp(18px,3vw,48px)}
button,select{font:inherit;color:inherit;cursor:pointer;background:transparent;border:0;padding:0}
button:focus-visible,select:focus-visible,summary:focus-visible,input:focus-visible{outline:3px solid #639bea;outline-offset:2px}
button:disabled{opacity:.35;cursor:default}
h1,h2,h3,p{margin:0}
header{background:#12283c;color:white}
header>div,.brand,.headnote,.line,.controls,.segment,.picker,.cap,.comparison,.taskline,.sectionTop,.labels,.telemetry,.note,.kpis,.key,.basis,.line-key{display:flex;align-items:center;gap:12px}
header>div,.line,.controls,.sectionTop,.note,.telemetry{justify-content:space-between}
header>div{min-height:51px}
.brand{font-size:16px;letter-spacing:-.02em;font-weight:650;gap:10px}
.brand span{font-size:12px;color:#c6d6e5;letter-spacing:.08em;font-weight:500;border-left:1px solid #465765;padding-left:13px;margin-left:4px}
.headnote{color:#d9e3eb;font-size:12.5px;gap:10px}
.headnote span+span:before{content:"";display:inline-block;width:3px;height:3px;border-radius:4px;background:#a5bbcb;margin:2px 10px 2px 0}
#reset{color:#eaf3fe;display:inline-flex;white-space:nowrap;align-items:center;gap:6px;border:1px solid #617486;border-radius:7px;padding:4px 10px;margin-left:8px;font-size:12px}
#reset:hover{background:#294159}
main{padding-bottom:30px}
.hero{padding-top:17px}
h1{font-size:clamp(23px,2.4vw,34px);line-height:1.14;font-weight:630;letter-spacing:-.038em}
h2{font-size:19px;letter-spacing:-.025em;font-weight:650}
h3{font-size:15px;letter-spacing:-.01em;font-weight:650}
.cap{font-size:clamp(22px,2.1vw,30px);letter-spacing:-.03em;color:var(--blue);font-weight:550;white-space:nowrap;gap:9px}
.cap svg{width:28px}
.muted,.small,.note{color:var(--quiet)}
.small{font-size:12.5px}
.hero p{margin-top:5px;color:var(--quiet)}
.taskline{gap:19px}
.controls{margin:15px 0 14px;gap:15px;flex-wrap:wrap}
.segment{border:1px solid #cbd6e1;background:#fff;gap:0;border-radius:9px;padding:3px;flex-shrink:0}
.segment button{font-weight:560;font-size:13px;white-space:nowrap;border-radius:6px;padding:5px 13px;color:#41576b}
.segment button:hover{background:#f0f4fc}
.segment button[aria-pressed=true]{color:var(--blue);background:#e5edfe;box-shadow:inset 0 0 0 1px #dce5fc}
#tasks button{min-width:80px;padding:5px 16px;font-size:14px}
#tasks button[aria-pressed=true]{background:var(--blue);color:#fff;box-shadow:none}
.picker{border-radius:8px;background:white;border:1px solid #cbd6e1;gap:0;white-space:nowrap;height:38px;flex-shrink:0}
.picker button{padding:0 10px;font-size:20px;line-height:34px;color:#31495e}
.picker select{font-size:13px;padding:0 5px;height:100%;font-weight:600;min-width:130px;text-align:center;border-left:1px solid #e4e9ef;border-right:1px solid #e4e9ef}
.kpis{font-size:12px;gap:15px;flex-wrap:wrap;justify-content:flex-end;color:var(--quiet)}
.kpis b{font-size:14px;color:var(--ink);font-weight:620;padding-left:4px}
.grid{display:grid;grid-template-columns:1.2fr 1fr;gap:16px}
.card{background:#fff;border:1px solid var(--stroke);border-radius:14px;box-shadow:0 3px 8px #2b3c5205;min-width:0;padding:18px 20px}
.sectionTop{flex-wrap:wrap;gap:6px}
.eyebrow{letter-spacing:.08em;text-transform:uppercase;font-size:11px;font-weight:680;line-height:1.25;color:var(--quiet)}
.metric button{padding:4px 11px;font-size:13px}
.basis{margin:9px 0 11px;gap:8px;font-size:12.5px;justify-content:space-between;flex-wrap:wrap}
.textchoice{display:flex;gap:13px}
.textchoice button{border-bottom:2px solid transparent;padding:2px 0;color:var(--quiet)}
.textchoice button[aria-pressed=true]{font-weight:600;border-color:var(--blue);color:var(--blue)}
.scoreRow{display:grid;grid-template-columns:1.2fr .8fr .87fr .87fr 1.28fr;gap:9px;width:100%;align-items:center;text-align:right;padding:0 10px;border-radius:8px;min-height:47px;font-size:14px}
.scoreRow>*{min-width:0}
.scoreRow>span:first-child{text-align:left}
.tableHead{color:var(--quiet);font-size:12px;min-height:33px;padding-bottom:4px}
.tableHead span:nth-child(2){text-align:center}
button.scoreRow{box-shadow:0 1px #eef1f4}
button.scoreRow:hover{background:#f4f7fc}
button.scoreRow[aria-pressed=true]{background:var(--tint);box-shadow:inset 3px 0 var(--blue)}
.scoreRow[aria-pressed=true] .method{color:var(--blue)}
.method{font-weight:600}
.ranks{display:flex;justify-content:center;align-items:center;gap:7px;font-size:13px;color:var(--quiet)}
.ranks i{font-style:normal;color:#758595}
.ranks b{width:24px;min-width:24px;line-height:24px;text-align:center;border-radius:6px;font-weight:650;color:var(--ink);background:#eef1f5}
.ranks b.first{background:#d6f1e8;color:#006653}
.current{font-weight:620}
.change{position:relative;display:grid;gap:3px;justify-items:end;font-weight:580;font-size:13px}
.track{width:100%;height:4px;position:relative;display:block;background:linear-gradient(to right,transparent 49.5%,#a7b3bf 49.5% 50.5%,transparent 50.5%)}
.track i{position:absolute;height:4px;border-radius:4px;background:currentColor;min-width:0}
.plus{color:var(--better)}.minus{color:var(--worse)}.same{color:var(--sub)}
.note{margin-top:12px;font-size:12px;align-items:flex-start;gap:10px}
.key{gap:13px;flex-wrap:wrap;flex-shrink:0}
.key span:before{display:inline-block;content:"";width:7px;height:7px;background:currentColor;border-radius:2px;margin-right:5px}
#context{line-height:1.45;border-top:1px solid var(--stroke);margin-top:12px;padding-top:10px;color:var(--quiet);font-size:12.5px}
.charthead{min-height:34px}
#selected{font-weight:640;font-size:15px;border-radius:7px;background:var(--tint);color:var(--blue);padding:4px 10px}
.chartbody{position:relative;min-width:0}
#curve{display:block;width:100%;height:216px;touch-action:pan-y;cursor:crosshair}
.chartlegend{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;font-size:12px;color:var(--quiet);gap:7px;margin:6px 0 1px}
.line-key{gap:7px}
.line-key i{display:inline-block;width:15px;height:3px;background:var(--blue);border-radius:1px}
.line-key.old i{background:var(--old)}
#zoom{color:var(--blue);font-size:12px;font-weight:570;text-decoration:underline;text-decoration-color:#c3d6fd;text-underline-offset:3px}
#zoom:disabled{display:none}
.telemetry{padding:5px 9px;background:#f2f5f9;border-radius:6px;font-size:12px;white-space:nowrap;color:var(--quiet);gap:6px}
.telemetry b{font-weight:620;color:var(--ink)}
#step{width:100%;margin:7px 0 3px;accent-color:var(--blue);height:12px;cursor:pointer}
.comparison{align-items:stretch;margin-top:8px;gap:10px}
.winner{flex:1;min-width:0;border:1px solid var(--stroke);border-radius:9px;padding:9px 12px 10px;font-size:12px;color:var(--quiet)}
.winner b{color:var(--ink);font-weight:600}
.winner .line{gap:4px;margin-bottom:3px}
.winner strong{font-weight:610;font-size:14px;color:var(--old)}
.winner.new strong{color:var(--blue)}
.winner .large{font-size:20px;color:var(--ink);font-weight:620;letter-spacing:-.025em}
.winner .line:nth-child(2){align-items:baseline}
.winner .line:nth-child(2)>span:last-child{font-size:13px;color:var(--ink)}
.winner .desc{font-size:12px;white-space:nowrap}
.winner .tag{font-size:11px;padding:2px 6px;border-radius:5px;background:#eef2f6;color:#415368}
.winner .tag.hit{color:#87461c;background:#fcecdc}
#hint{font-size:12px;margin:9px 0 0;color:var(--quiet)}
.lower{margin-top:16px}
.detailsTop{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:5px;margin-bottom:10px}
.summary{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
.mini{border-radius:9px;padding:9px 13px 10px;background:#f4f6fa;font-size:13px}
.mini .line{gap:6px}
.mini .line:nth-child(2){margin-top:8px;justify-content:flex-start;font-weight:620;font-size:15px}
.mini .line:nth-child(2) i{font-style:normal;color:#7790aa;font-size:12px}
.mini .line:nth-child(3){font-size:12px;color:var(--quiet);margin-top:3px}
details{margin-top:12px;border-top:1px solid #d5dfe6}
summary{list-style:none;padding:12px 1px 5px;font-weight:610;cursor:pointer}
summary:after{float:right;content:"+";font-size:21px;line-height:1;color:#4d6784}
summary::-webkit-details-marker{display:none}
details[open] summary:after{content:"−"}
table{border-collapse:collapse;font-size:13px;text-align:right;width:100%;white-space:nowrap}
th,td{font-variant-numeric:tabular-nums;padding:9px 7px;border-bottom:1px solid #e5e9f0}
th{font-size:12px;color:var(--quiet);font-weight:580}
td:first-child,th:first-child{text-align:left}
.scroller{overflow-x:auto;background:white;border-radius:8px;margin:10px 0}
.selected{font-weight:650;color:var(--blue);background:var(--tint)}
.definitions{display:grid;grid-template-columns:1fr 1fr;gap:20px;padding:7px 2px 17px;color:var(--quiet)}
.definitions p+p{margin-top:7px}
footer{padding-top:12px;color:var(--quiet);font-size:12px}
@media(min-width:1200px) and (max-height:840px){
  header>div{min-height:44px}.hero{padding-top:14px}.controls{margin:11px 0 12px}.card{padding:14px 17px}
  .scoreRow:not(.tableHead){min-height:44px}#curve{height:193px}.lower{margin-top:12px}
}
@media(max-width:1210px){
  .grid{grid-template-columns:1.16fr 1fr;gap:12px}.card{padding:15px}.scoreRow{gap:6px;font-size:13px;padding:0 8px}.change{font-size:12.5px}
  .controls{gap:10px}#tasks button{padding:5px 10px;min-width:70px}.picker select{min-width:116px}.kpis{gap:10px}.kpis b{font-size:13px}
  .winner{padding:9px}.note{flex-wrap:wrap;gap:6px}.summary{gap:8px}.mini{padding:9px}
}
@media(max-width:1050px){
  .grid{grid-template-columns:1fr 1fr}.controls{flex-wrap:nowrap;flex-direction:column;align-items:stretch}.kpis{justify-content:space-between}
  .scoreRow{padding:0 6px;font-size:12.5px;gap:5px;grid-template-columns:1.1fr .68fr .95fr .95fr 1fr}.change{font-size:12px}.ranks{gap:4px}.ranks b{min-width:20px;width:20px}
  #tasks button{min-width:90px}.winner .desc{white-space:normal}.summary{grid-template-columns:1fr 1fr}
  .headnote span:first-child{display:none}
}
@media(max-width:920px){
  .grid{grid-template-columns:1fr}.scoreRow{font-size:14px;gap:10px;grid-template-columns:1.1fr .85fr .9fr .9fr 1.2fr}.change{font-size:13px}
  .scoreRow:not(.tableHead){min-height:42px}.hero p{font-size:13px}.note{flex-wrap:nowrap}.definitions{grid-template-columns:1fr}
  .winner .desc{white-space:nowrap}
}
@media(max-width:690px){
  main,header>div{padding-left:12px;padding-right:12px}.brand{font-size:14px}.brand span{font-size:11px}.headnote span{display:none}
  .taskline{gap:10px;flex-wrap:wrap}#tasks{flex:1;display:grid;grid-template-columns:repeat(4,1fr);width:100%;min-width:288px}
  #tasks button{min-width:0;padding:6px 8px}.picker{width:100%;justify-content:space-between;height:34px}.picker select{flex:1}
  .picker button{padding:0 15px}.kpis{display:grid;grid-template-columns:1fr 1fr;gap:3px 10px;font-size:12px}
  .kpis b{font-size:12px}.hero{padding-top:14px}.hero p{font-size:12px}.cap{font-size:21px}.cap svg{width:20px}
  .hero .line{gap:8px}h1{font-size:22px}h2{font-size:17px}.card{padding:12px}
  .scoreRow{font-size:12px;gap:5px;grid-template-columns:1.05fr .68fr 1fr 1fr 1.05fr}
  .ranks{font-size:12px;gap:3px}.change{font-size:11.5px}.tableHead{font-size:11px}.note{flex-wrap:wrap}
  .winner{padding:8px}.winner .desc{white-space:normal}.winner .line:nth-child(2){flex-wrap:wrap;gap:0 6px}
  .winner .line:nth-child(2)>span:last-child{font-size:12px}.winner .large{font-size:17px}
  .comparison{gap:7px}.telemetry{font-size:11px;flex-wrap:wrap}.telemetry span{white-space:nowrap}
  .summary{grid-template-columns:1fr 1fr}.mini .line:nth-child(2){font-size:13px;flex-wrap:wrap}
  .mini .line:nth-child(3){align-items:flex-start;flex-direction:column;gap:2px}
}
@media(max-width:480px){
  .hero .line{align-items:flex-start;flex-direction:column-reverse;gap:4px}.hero p{margin-top:6px}
  .cap{font-size:18px}.metric button{padding:4px 9px}.basis{font-size:12px}.textchoice{gap:12px}
  .scoreRow{font-size:11.5px;gap:3px;padding:0 3px;grid-template-columns:1.04fr .61fr 1fr 1fr 1.04fr}
  .scoreRow .method{font-size:11.5px}.ranks{font-size:11px;gap:1px}.ranks b{min-width:16px;width:16px;line-height:21px}
  .ranks i{font-size:9px}.change{font-size:11px}.tableHead{font-size:10px}
  button.scoreRow[aria-pressed=true]{box-shadow:inset 0 -2px var(--blue)}
  .note{font-size:11.5px}.winner .tag{font-size:10px;padding:2px 3px}
  .chartlegend{gap:4px 10px;font-size:11px}.charthead{min-height:28px}
  .small{font-size:12px}.mini{font-size:12px}.mini .line:nth-child(2){font-size:12px}
}
@media(max-width:365px){
  .card{padding:10px 8px}.scoreRow{font-size:10.5px;padding:0 2px}.scoreRow .method{font-size:10.5px}.change{font-size:10.5px}
  .ranks i{display:none}.ranks{gap:1px}.winner .line:first-child{align-items:flex-start;flex-wrap:wrap}
  .chartlegend{font-size:10.5px}.summary{grid-template-columns:1fr}.brand span{display:none}
}
@media print{body{background:white}header{color:var(--ink);background:none}main,header>div{padding:0}#reset{display:none}*{print-color-adjust:exact}.card{break-inside:avoid}}
</style>
</head>
<body>
<header><div>
 <div class="brand"><svg width="26" height="25" viewBox="0 0 26 25" aria-hidden="true"><path d="M1 22V15H8V8H16V2H25" fill="none" stroke="#92bbff" stroke-width="3"/><path d="M9 22V16H17V10H25" fill="none" stroke="#6bdebd" stroke-width="3"/></svg>CanopyBoost <span>243 / 244</span></div>
 <div class="headnote"><span>4 источника</span><span>16 разрезов</span><span>293 пробы на лимит</span><button id="reset">↺ &nbsp;Сбросить</button></div>
</div></header>
<main>
 <section class="hero">
  <div class="line"><h1>Горизонт обучения</h1><div class="cap">384<svg viewBox="0 0 28 16" aria-hidden="true"><path d="M0 8h26m-7-7 7 7-7 7" fill="none" stroke="currentColor" stroke-width="1.8"/></svg>1 536 шагов</div></div>
  <p>Как изменилось качество на тех же данных и настройках, когда лимит числа деревьев вырос в четыре раза?</p>
 </section>
 <div class="controls">
  <div class="taskline">
   <div id="tasks" class="segment" role="group" aria-label="Задача">
    <button data-key="year">Year</button><button data-key="sgemm">SGEMM</button><button data-key="cook">Cook</button><button data-key="jannis">Jannis</button>
   </div>
   <div class="picker"><button id="prev" aria-label="Предыдущий разрез">‹</button><select id="split" aria-label="Разрез"></select><button id="next" aria-label="Следующий разрез">›</button></div>
  </div>
  <div class="kpis" id="sample"></div>
 </div>
 <div class="grid">
  <section class="card">
   <div class="sectionTop">
    <h2>Внешний тест</h2>
    <div id="metric" class="segment metric" role="group" aria-label="Тестовая метрика">
     <button data-key="logloss">Log loss</button><button data-key="auc">AUC</button><button data-key="brier">Brier</button>
    </div>
   </div>
   <div class="basis">
    <div class="textchoice" id="scope" role="group" aria-label="Усреднение тестовых результатов"><button data-key="split">Этот разрез</button><button data-key="mean">Среднее по задаче</button></div>
    <span class="muted" id="order"></span>
   </div>
   <div class="scoreRow tableHead"><span>Метод</span><span>Место</span><span>384</span><span>1 536</span><span>Изменение</span></div>
   <div id="scores" role="group" aria-label="Выберите метод для графика"></div>
   <div class="note"><span>Разность 1 536 − 384. Выберите строку для графика.</span><div class="key"><span class="plus">лучше</span><span class="minus">хуже</span></div></div>
   <p id="context"></p>
  </section>
  <section class="card">
   <div class="sectionTop charthead"><h2>Внутренняя валидация</h2><span id="selected"></span></div>
   <p class="small" id="fitTitle"></p>
   <div class="chartlegend"><span class="line-key old"><i></i>До шага 384</span><span id="extended" class="line-key"><i></i>После 384</span><button id="zoom">От шага 384</button></div>
   <div class="chartbody">
    <svg id="curve" role="img" aria-label="Накопленный минимум валидационной потери по шагам и настройкам"></svg>
    <div id="readout" class="telemetry"></div>
    <input id="step" type="range" min="1" value="1" aria-label="Шаг валидации">
   </div>
   <div id="winners" class="comparison"></div>
   <p id="hint"></p>
  </section>
 </div>
 <section class="card lower">
  <div class="detailsTop"><h2>Canopy против соперников</h2><span class="small">Средняя разность Log loss по Year, SGEMM и Cook · меньше нуля в пользу Canopy</span></div>
  <div id="summary" class="summary"></div>
  <p class="small" style="margin-top:10px">Слева — лимит 384, справа — 1 536. Внутри задачи усреднены две оценки на общем тесте. У трёх задач равный вес, победа требует снижения более чем на 10⁻¹². Jannis оценивается отдельно. Фиксация настроек не уравнивает время обучения.</p>
 </section>
 <details id="settings">
  <summary id="settingTitle">Подробности настроек</summary>
  <p class="small">У каждой настройки свой минимум по шагам. Выделены победители по внутренней Log loss. № — порядок пробы в журнале. Последний столбец каждой группы показывает число проверенных шагов.</p>
  <div class="scroller"><table>
   <thead><tr><th rowspan="2">№</th><th rowspan="2">Глубина / листья</th><th rowspan="2">Темп</th><th colspan="3">Лимит 384</th><th colspan="3">Лимит 1 536</th></tr>
   <tr><th>Минимум</th><th>Шаг</th><th>Проверено</th><th>Минимум</th><th>Шаг</th><th>Проверено</th></tr></thead>
   <tbody id="options"></tbody>
  </table></div>
 </details>
 <details>
  <summary>Как устроено сравнение</summary>
  <div class="definitions">
   <div><p>Каждому методу повторили его набор проб из опыта 243. Состав настроек различается между методами. Все кривые совпадают до прежнего лимита или ранней остановки. Если 50 шагов подряд нет строгого улучшения, проба завершается.</p>
    <p>Высота линии на шаге t — наименьшая внутренняя Log loss среди всех настроек и проверенных шагов ≤ t. Настройка, давшая минимум, может меняться. При равенстве берётся первая проба и её первый такой шаг. Линия обрывается, когда больше не осталось проб.</p>
    <p>На внешнем тесте оценена только итоговая модель каждого лимита. Её заново обучали до выбранной длины на всех доступных обучающих строках, включая валидацию. Изменение метрики в интерфейсе не меняет подбор.</p></div>
   <div><p>Места посчитаны по неокруглённым значениям выбранной тестовой метрики. При равенстве делится среднее место. Порядок строк соответствует лимиту 1 536. Полосы отражают знаковое изменение на общей для семи строк шкале.</p>
    <p>Canopy сравнивает обычный порог с правилами на двух полях, учитывая штраф за сложность пары. Axis оставляет обычные пороги, Corner исключает диагональные правила, Free снимает штраф. У каждого варианта собственная последовательность деревьев. Ещё три метода реализованы в независимых библиотеках.</p>
    <p>Все источники знакомы по предыдущим опытам. Сравнение показывает чувствительность к лимиту на этих данных. Перенос результатов на другие задачи требует отдельной проверки.</p></div>
  </div>
 </details>
 <footer>Исследования 243 и 244 · Семь методов · Все значения из локальных журналов · Без обращения к сети</footer>
</main>
<script type="application/json" id="panel">__PANEL__</script>
<script>
"use strict";

const $ = id => document.getElementById(id);
const panel = JSON.parse($("panel").textContent);
const names = {canopy:"Canopy",axis:"Axis",corner:"Corner",free:"Free",catboost:"CatBoost",lightgbm:"LightGBM",xgboost:"XGBoost"};
const about = {
 year:"Year · Вышла ли запись в 2000 году или позже, судя по тембру?",
 sgemm:"SGEMM · Медианное время умножения матриц до 100 мс включительно.",
 cook:"Cook · Наличие гаража по данным реестра. В тесте 55 отложенных районов.",
 jannis:"Jannis · Десять разных тестовых блоков. Обучающие выборки перекрываются."
};
const caps = [384,1536], basics = ["year","sgemm","cook"];
const mean = a => a.reduce((x,y)=>x+y,0)/a.length;
const fmt = (x,k=6) => x.toFixed(k).replace(".",",");
const number = n => String(n).replace(/\B(?=(\d{3})+(?!\d))/g,"\u202f");
const signed = d => d===0 ? "0,000000" : (d>0?"+":"−") +
  (Math.abs(d)<.0000005 ? Math.abs(d).toExponential(1).replace(".",",") : fmt(Math.abs(d)));
const shade = x => x===0?"same":x<0?"plus":"minus";
const rank = (v,all) => 1 + all.filter(k=>k<v).length + (all.filter(k=>k===v).length-1)/2;
const place = k => String(k).replace(".",",");
const clean = () => ({task:"year",id:0,model:"canopy",metric:"logloss",scope:"split",zoom:false});
let state = clean();
let graph;
const current = () => panel[state.task][state.id];
const method = () => current().models[state.model];
function buttons(id,key) {
 document.querySelectorAll("#"+id+" [data-key]").forEach(b=>b.setAttribute("aria-pressed",b.dataset.key===key));
}
function setup(){
 const {task,id}=state, c=current(), cuts=panel[task];
 buttons("tasks",task);
 $("split").innerHTML=cuts.map((x,i)=>'<option value="'+i+'">'+
   (x.block===null?"Подбор "+(i+1):"Блок "+x.block)+" · "+x.seed+"</option>").join("");
 $("split").value=String(id);
 $("prev").disabled=id===0; $("next").disabled=id===cuts.length-1;
 $("sample").innerHTML=[["Обучение",c.n],["Валидация",c.v],["Тест",c.test],["Полей",c.p]]
    .map(([k,v])=>"<span>"+k+" <b>"+number(v)+"</b></span>").join("");
 test(); validation();
}
function test(){
 const {task,id,metric,scope,model}=state, many=scope==="mean", reverse=metric==="auc";
 const xs=many?panel[task]:[current()], direction=reverse?-1:1;
 buttons("metric",metric); buttons("scope",scope);
 $("order").textContent=reverse?"↑ Больше — лучше":"↓ Меньше — лучше";
 const list=Object.keys(names).map(name=>{
   const [a,b]=caps.map((_,j)=>mean(xs.map(x=>x.models[name].runs[j][metric])));
   return {name,a,b,d:b-a};
 });
 const span=Math.max(...list.map(r=>Math.abs(r.d))), ranks=key=>list.map(x=>direction*x[key]);
 const aRank=ranks("a"), bRank=ranks("b");
 list.sort((x,y)=>direction*(x.b-y.b));
 $("scores").innerHTML=list.map(({name,a,b,d})=>{
   const left=rank(a*direction,aRank), right=rank(b*direction,bRank);
   const length=span?50*Math.abs(d)/span:0;
   return '<button class="scoreRow" data-name="'+name+'" aria-pressed="'+(name===model)+'" title="'+
      names[name]+' · '+fmt(a,10)+' → '+fmt(b,10)+'">'+
      '<span class="method">'+names[name]+'</span><span class="ranks">'+place(left)+
      '<i>→</i><b class="'+(right<2?"first":"")+'">'+place(right)+'</b></span>'+
      '<span>'+fmt(a)+'</span><span class="current">'+fmt(b)+'</span>'+
      '<span class="change '+shade(direction*d)+'">'+signed(d)+'<i class="track"><i style="left:'+
       (d<0?50-length:50)+'%;width:'+length+'%"></i></i></span></button>';
 }).join("");
 $("context").textContent=about[task]+(task==="jannis"?
    (many?" В таблице среднее по 10 блокам.":" Тестовый блок "+current().block+", валидационный "+current().valid+"."):
    " У двух подборов общий внешний тест."+(many?" В таблице среднее двух оценок.":""));
}
function aggregate(){
 $("summary").innerHTML=["axis","catboost","lightgbm","xgboost"].map(m=>{
   const gaps=caps.map((_,k)=>basics.map(task=>mean(panel[task].map(c=>
      c.models.canopy.runs[k].logloss-c.models[m].runs[k].logloss))));
   const [old,now]=gaps.map(mean), wins=gaps.map(a=>a.filter(d=>d < -1e-12).length);
   const value=x=>'<span class="'+shade(x)+'">'+signed(x)+'</span>';
   return '<div class="mini"><div class="line"><strong>'+names[m]+'</strong></div>'+
    '<div class="line">'+value(old)+' <i>→</i> '+value(now)+'</div>'+
    '<div class="line"><span>Победы Canopy</span><span>'+wins[0]+' из 3 → '+wins[1]+' из 3</span></div></div>';
 }).join("");
}
// Every step compares all evaluated configurations. A previous minimum persists
// after its trial stops. Ties prefer the earliest trial, then its first minimum.
function frontier(trials){
 const count=Math.max(...trials.map(q=>q.curve.length)), out=[null];
 let win={loss:Infinity,index:-1,step:0};
 for(let t=1;t<=count;t++){
   trials.forEach(({curve},index)=>{
     const loss=curve[t-1];
     if(loss<win.loss || (loss===win.loss && index<win.index)) win={loss,index,step:t};
   });
   out.push(win);
 }
 return out;
}
function describe(p){
 return (p.num_leaves?"Листья "+p.num_leaves:"Глубина "+(p.depth??p.max_depth));
}
const rate = p => String(p.learning_rate).replace(".",",");
function validation(){
 const c=current(), {runs,trials}=method(), series=frontier(trials), end=series.length-1;
 $("selected").textContent=names[state.model];
 $("fitTitle").textContent="Минимум Log loss по шагам и настройкам · "+
    (c.block===null?"подбор "+(state.id+1):"валидация на блоке "+c.valid)+" · "+c.seed;
 $("winners").innerHTML=caps.map((cap,k)=>{
   const {pick,steps}=runs[k], best=trials[pick], loss=best.curve[steps-1], limit=Math.min(cap,end);
   const {index,step}=series[limit];
   if(index!==pick || step!==steps) throw Error("Inconsistent winner");
   return '<div class="winner'+(k?' new':'')+'"><div class="line"><strong>До '+number(cap)+
       '</strong><span class="tag'+(steps===cap?' hit':'')+'">Проба №'+(pick+1)+'</span></div>'+
       '<div class="line"><span>Шаг <b class="large">'+number(steps)+'</b></span><span title="Минимум Log loss на валидации">'+fmt(loss)+'</span></div>'+
       '<div class="desc">'+describe(best.params)+' · темп '+rate(best.params)+'</div>'+
       '<div>Проверено шагов <b>'+number(Math.min(best.curve.length,cap))+'</b></div></div>';
 }).join("");
 const hit=caps.map(cap=>trials.filter(t=>t.curve.length>=cap).length);
 const at=caps.filter((cap,k)=>runs[k].steps===cap).map(number);
 $("hint").textContent= "Проб на лимите "+hit[0]+" из "+trials.length+" → "+hit[1]+" из "+trials.length+". "+
    (runs[0].pick===runs[1].pick?"Победила та же настройка.":"Победила другая настройка.")+" "+
    (at.length?"Минимум на границе "+at.join(" и ")+".":"Оба минимума до границы.");
 $("settingTitle").textContent="Все пробы · "+names[state.model]+" · "+c.seed;
 $("options").innerHTML=trials.map(({params,curve},index)=>{
   return '<tr><td>'+(index+1)+'</td><td>'+describe(params)+'</td><td>'+rate(params)+'</td>'+
     caps.map((cap,k)=>{
       const part=curve.slice(0,cap), loss=Math.min(...part), round=part.indexOf(loss)+1;
       return [fmt(loss,8),number(round),number(part.length)].map(t=>'<td'+
        (index===runs[k].pick?' class="selected"':'')+'>'+t+'</td>').join("");
     }).join("")+'</tr>';
 }).join("");
 if(end<=384)state.zoom=false;
 $("extended").innerHTML=end<=384?"Все пробы завершены":'<i></i>После 384';
 $("zoom").disabled=end<=384; $("zoom").textContent=state.zoom?"Вся кривая":"От шага 384";
 $("zoom").setAttribute("aria-pressed",state.zoom);
 const from=state.zoom?384:1;
 graph={series,from,end};
 $("step").min=from; $("step").max=end; $("step").value=end;
 draw();
}

function draw(){
 const {series,from,end}=graph;
 const svg=$("curve"), width=svg.clientWidth, height=svg.clientHeight;
 const top=20, bottom=height-28, right=width-18;
 const upper=series[from].loss, lower=series[end].loss;
 const span=Math.max(upper-lower,1e-8), decimals=Math.max(3,Math.min(9,Math.ceil(-Math.log10(span))+2));
 const left=23+7*decimals;
 const x=t=>left+(t-from)*(right-left)/Math.max(1,end-from);
 const y=v=>top+(upper-v)*(bottom-top)/span;
 svg.setAttribute("viewBox","0 0 "+width+" "+height);
 const old="#a45419", main="#2456bc";
 const text=(x,y,s,anchor="middle",color="#52667c")=>'<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+
   '" fill="'+color+'" font-size="11.5">'+s+'</text>';
 const line=(x,y,x2,y2,stroke="#e1e7ef",dash="none")=>'<line x1="'+x+'" y1="'+y+'" x2="'+x2+'" y2="'+y2+
   '" stroke="'+stroke+'" stroke-dasharray="'+dash+'"/>';
 const marker=(t,color,size)=>'<circle cx="'+x(t)+'" cy="'+y(series[t].loss)+'" r="'+size+
    '" fill="'+color+'" stroke="white" stroke-width="1.5"/>';
 let html="";
 for(let i=0;i<=4;i++){
   const val=upper-span*i/4, v=y(val);
   html+=line(left,v,right,v)+text(left-8,v+4,fmt(val,decimals),"end");
 }
 const change=from<384&&end>384;
 if(change)html+=line(x(384),top-8,x(384),bottom+3,"#a36b40","3 4");
 const ticks=[from,end];
 const candidates=change?[384]:[];
 const scale=Math.max(2,Math.floor((right-left)/68));
 for(let k=1;k<scale;k++)candidates.push(Math.round(from+(end-from)*k/scale));
 candidates.forEach(t=>{
   if(ticks.every(n=>Math.abs(x(n)-x(t))>46)) ticks.push(t);
 });
 for(const t of new Set(ticks)){
   html+=line(x(t),bottom,x(t),bottom+4,"#9baabb")+text(x(t),bottom+19,number(t),"middle",t===384?old:"#52667c");
 }
 function trace(a,b,color){
   if(b<=a)return "";
   let d="M"+x(a).toFixed(2)+" "+y(series[a].loss).toFixed(2);
   for(let t=a+1;t<=b;t++) {
     if(t===b || series[t].loss!==series[t-1].loss || series[t+1].loss!==series[t].loss)
       d+="L"+x(t).toFixed(2)+" "+y(series[t].loss).toFixed(2);
   }
   return '<path d="'+d+'" stroke-width="2.4" stroke-linejoin="round" fill="none" stroke="'+color+'"/>';
 }
 html+=trace(from,Math.min(384,end),old)+trace(Math.max(from,384),end,main);
 const [first,second]=method().runs.map(r=>r.steps);
 if(first>=from)html+=marker(first,old,first===second?6:4.5);
 if(second>=from)html+=marker(second,main,first===second?3.5:4.5);
 svg.innerHTML=html+'<g id="pointer" pointer-events="none"></g>';
 graph.x=x;graph.y=y;graph.left=left;graph.right=right;
 graph.cross=t=>line(x(t),top-6,x(t),bottom,"#788c9e","3 3")+
    '<circle cx="'+x(t)+'" cy="'+y(series[t].loss)+'" r="6.5" fill="none" stroke="#1b364d" stroke-width="1.5"/>';
 seek(Number($("step").value));
}
function seek(t){
 const {series,cross}=graph, w=series[t];
 $("step").value=t;
 $("pointer").innerHTML=cross(t);
 $("readout").innerHTML="<span>Шаг <b>"+number(t)+"</b></span><span>Мин. <b>"+fmt(w.loss,7)+
   "</b></span><span>Проба <b>№"+(w.index+1)+"</b> · шаг <b>"+number(w.step)+"</b></span>";
}
$("curve").addEventListener("pointermove",e=>{
 const {left,right,from,end}=graph;
 const k=(e.clientX-$("curve").getBoundingClientRect().left-left)/(right-left);
 seek(Math.round(from+Math.max(0,Math.min(1,k))*(end-from)));
});
$("step").addEventListener("input",e=>seek(Number(e.target.value)));
$("zoom").onclick=()=>{state.zoom=!state.zoom; validation()};
$("reset").onclick=()=>{state=clean();$("settings").open=false;setup()};
function split(i){state.id=i;state.zoom=false;setup()}
$("prev").onclick=()=>split(state.id-1);
$("next").onclick=()=>split(state.id+1);
$("split").onchange=e=>split(Number(e.target.value));
$("scores").onclick=e=>{
 const b=e.target.closest("[data-name]");
 if(!b)return;
 state.model=b.dataset.name;state.zoom=false;
 for(const row of $("scores").children)row.setAttribute("aria-pressed",row===b);
 validation();
};
for(const [id,key] of [["metric","metric"],["tasks","task"],["scope","scope"]]){
 $(id).onclick=e=>{
   const b=e.target.closest("[data-key]");
   if(!b||b.dataset.key===state[key])return;
   state[key]=b.dataset.key;
   if(key==="task")split(0);else test();
 };
}
aggregate();setup();
window.addEventListener("resize",draw);
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--build", action="store_true")
    action.add_argument("--check", action="store_true")
    args = parser.parse_args()
    page = render()
    if args.build:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_bytes(page)
    elif not OUTPUT.is_file() or OUTPUT.read_bytes() != page:
        raise SystemExit("Missing or changed Horizon.html. Run with --build to regenerate.")
    print("Built" if args.build else "Verified", OUTPUT.name, len(page), "bytes")


if __name__ == "__main__":
    main()
