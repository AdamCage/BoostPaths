// Exercise the actual embedded script offline. No DOM package or network needed.
// Tests the generated content and filters, not visual layout.
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const file = path.join(__dirname, "../../results/consolidation/c01/REPORT.html");
const html = fs.readFileSync(file, "utf8");
const embedded = html.split('<script type="application/json" id="source">')[1].split('</script>')[0];
const source = html.split("<script>")[1].split("</script>")[0];
assert.equal(source, fs.readFileSync(path.join(__dirname,"report.js"),"utf8"));
const nodes = {};
const element = id => nodes[id] ??= {textContent:"",innerHTML:"",dataset:{},offsetTop:0,
    scrollIntoView(){},querySelector(){return this;}};
element("source").textContent=embedded;
const location={hash:"#overview"};
const document={getElementById:element,querySelectorAll:()=>[],addEventListener(){}};
const window={addEventListener(){},scrollTo(){}};
const checks = [
"let checked=0;",
"function view(route){",
" location.hash='#'+route; render();",
" assert.ok($('root').innerHTML.length>160,route);",
" assert.ok(!/(NaN|>undefined<|>Infinity<)/.test($('root').innerHTML), route); checked++;",
"}",
"for (const section of Object.keys(nav)) view(section);",
"for (const id of ['001','131','253','262','265']) {view('history/'+id);view('graph/'+id);}",
"prefs.status='reserved';filterHistory();assert.equal($('counter').textContent,'1 / 265');",
"for (const name of Object.keys(sets)){",
" for (const mode of unique(sets[name].ranking.map(r=>r.mode))){",
"  if (official.includes(name)){",
"   prefs.panel=name;prefs.mode=mode;",
"   for(const ref of ['lightgbm','catboost','xgboost',choice.budget]){prefs.ref=ref;view('compare');}",
"   view('cost');view('changes');",
"  } else {prefs.ab=name;prefs.abmode=mode;view('ablation');}",
" }",
"}",
"console.log('sections and control settings',checked,'panels',Object.keys(sets));"
].join("\n");
vm.runInNewContext(source+"\n"+checks,{console,location,document,window,assert},{timeout:20000});
