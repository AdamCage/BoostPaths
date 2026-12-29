"""Assemble a local single-file reading edition with native MathML and embedded plots."""

import base64
import html
import re
from pathlib import Path

import pypandoc

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "outputs" / "review-061" / "BoostPaths-review.html"
PARTS = {
    "README": "Выводы",
    "evidence": "Проверка 060–061",
    "mechanism": "Новые эксперименты",
    "roadmap": "План исследования",
    "publication": "Новизна и журналы",
    "math": "Доказательства",
    "implementation": "Код и данные",
    "history": "Опыты 001–059",
    "probe_plan": "План симуляции",
    "reproduce": "Воспроизведение",
}
CSS = """
:root {--ink:#172e42;--teal:#086f67;--line:#dce4e9;--muted:#49637a;
--paper:#fff;--faint:#f4f7f8;scroll-behavior:smooth}
* {box-sizing:border-box}
body {margin:0;color:var(--ink);background:var(--paper);font:17px/1.68 'Segoe UI',system-ui,sans-serif}
aside {position:fixed;top:0;left:0;bottom:0;width:17rem;background:var(--faint);
border-right:1px solid var(--line);padding:2rem 1.3rem;overflow:auto}
main {margin-left:17rem;padding:2.5rem 5vw 6rem;max-width:83rem}
nav {display:grid;gap:.22rem}
nav a {display:flex;align-items:baseline;color:var(--ink);text-decoration:none;
padding:.49rem .42rem;font-size:.92rem;line-height:1.35;border-radius:.3rem}
nav b {color:var(--teal);font-size:.77rem;min-width:1.8rem;font-variant-numeric:tabular-nums}
nav a:hover,nav a.active {background:#dceeea;color:#06534c}
.brand {font-size:1.5rem;font-weight:750;letter-spacing:-.04em;margin-left:.45rem}
.meta {color:var(--muted);font-size:.82rem;margin:0 0 1.6rem .45rem}
section {padding-top:2rem;scroll-margin-top:1rem}
section+section {margin-top:5rem;border-top:2px solid var(--ink)}
.chap {font-size:.79rem;letter-spacing:.11em;text-transform:uppercase;
color:var(--teal);font-weight:700}
h1,h2,h3 {line-height:1.22;letter-spacing:-.023em;text-wrap:balance}
h1 {font-size:clamp(2rem,3vw,2.85rem);margin:.7rem 0 1.7rem}
h2 {font-size:1.65rem;margin:3.1rem 0 .92rem}
h3 {font-size:1.27rem;margin:2.15rem 0 1rem}
p,li {max-width:86ch}
li+li {margin-top:.7rem}
li::marker {color:var(--teal);font-weight:600}
a {color:var(--teal);text-underline-offset:.14rem;text-decoration-thickness:1px;overflow-wrap:anywhere}
a:hover {color:#093e66}
img {width:100%;display:block}
.figure,figure {margin:1.4rem 0}
figcaption {font-size:.92rem;color:var(--muted)}
.table {max-width:100%;overflow:auto;margin:1.5rem 0}
table {border-collapse:collapse;font-variant-numeric:tabular-nums;
font-size:.9rem;line-height:1.46;width:100%}
th,td {padding:.69rem .76rem;vertical-align:top;border-bottom:1px solid var(--line)}
th {background:#244661;color:white;text-align:left}
th a {color:white}
td[style*="right"], th[style*="right"] {white-space:nowrap}
tbody tr:nth-child(even) {background:var(--faint)}
blockquote {background:#edf7f4;padding:.6rem 1.25rem;border-left:3px solid var(--teal);margin:1.5rem 0}
pre,code {font: .89em/1.5 Consolas,monospace;background:var(--faint)}
pre {overflow:auto;padding:1rem}
math[display="block"] {display:block;max-width:100%;overflow:auto;padding:.6rem 0;margin:1rem 0}
math {font-family:'Cambria Math','STIX Two Math',math}
.up {font-size:.85rem;display:inline-block;margin-top:1rem}
@media(max-width:950px){aside {position:static;width:auto;padding:1.2rem} nav{grid-template-columns:repeat(auto-fit,minmax(12rem,1fr))}
main {margin-left:0;padding:1.25rem}body{font-size:16px}section{padding-top:1.25rem}}
@media print{aside,.up {display:none} main {margin:0;padding:0;max-width:none}body{font-size:10pt}
section+section{break-before:page;border:0;margin:0}
h1,h2,h3 {break-after:avoid}tr,img,math[display="block"]{break-inside:avoid}
pre{white-space:pre-wrap} a{color:inherit} th{color:#111} .table{overflow:visible}
td[style*="right"],th[style*="right"]{white-space:normal}}
@media(prefers-reduced-motion:reduce){:root{scroll-behavior:auto}}
"""
JS = """
const sections=[...document.querySelectorAll('section')];
const links=[...document.querySelectorAll('nav a')];
function highlight(){
 const active=sections.filter(s=>s.getBoundingClientRect().top<=100).pop() || sections[0];
 links.forEach(l=>l.classList.toggle('active',l.hash==='#'+active.id));
}
addEventListener('scroll',highlight,{passive:true});highlight();
"""


def local_link(match):
    attr, url = match.groups()
    if url.startswith(("https://", "http://", "#")):
        return match.group()
    file = url.split("#")[0]
    target = HERE / file
    assert target.exists(), file
    if attr == "src":
        assert target.suffix == ".png"
        encoded = base64.b64encode(target.read_bytes()).decode("ascii")
        return f'src="data:image/png;base64,{encoded}"'
    if file in {k + ".md" for k in PARTS}:
        return f'href="#{target.stem}"'
    return f'href="../../research/review-061/{url}"'


def main():
    blocks, nav = [], []
    for i, (name, title) in enumerate(PARTS.items(), 1):
        content = (HERE / (name + ".md")).read_text(encoding="utf-8")
        page = pypandoc.convert_text(
            content,
            "html5",
            format="gfm+tex_math_dollars",
            extra_args=[
                "--mathml",
                "--wrap=none",
                "--syntax-highlighting=none",
                "--id-prefix=" + name + "-",
            ],
        )
        page = re.sub(r'(src|href)="([^"]+)"', local_link, page)
        page = page.replace("<table>", '<div class="table"><table>').replace(
            "</table>", "</table></div>"
        )
        header = f'<div class="chap">{i:02} · {html.escape(title)}</div>'
        blocks.append(
            f'<section id="{name}">{header}{page}<a class="up" href="#top">↑ К оглавлению</a></section>'
        )
        nav.append(f'<a href="#{name}"><b>{i:02}</b>{html.escape(title)}</a>')
    document = f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>BoostPaths · Научное ревью 001–061</title><style>{CSS}</style></head>
<body id="top"><aside><div class="brand">BoostPaths</div>
<div class="meta">Ревью v0.42.0 · 27.12.2026</div><nav>{"".join(nav)}</nav></aside>
<main>{"".join(blocks)}</main><script>{JS}</script></body></html>"""
    OUT.parent.mkdir(exist_ok=True, parents=True)
    OUT.write_text(document, encoding="utf-8")
    print(
        OUT,
        document.count("<math "),
        document.count("<table"),
        document.count("data:image/png"),
    )


if __name__ == "__main__":
    main()
