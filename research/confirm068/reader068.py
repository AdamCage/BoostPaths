"""Build the 068 report with local navigation, embedded charts and native MathML."""

import base64
import re
import sys
from pathlib import Path

import pypandoc

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "outputs" / "confirm068" / "BoostPaths-068.html"
sys.path.insert(0, str(HERE.parent / "review-061"))
from reader import CSS, JS

PARTS = {
    "../068": "Результат проверки",
    "README": "Бюджет и устойчивость",
    "mechanism": "Когда меняется прогноз",
    "case": "Один случай на SLID",
    "reproduce": "Как проверить расчёты",
    "../protocols/068": "Хронология",
    "plan": "План внешней проверки",
    "groups": "Группировка задач",
    "slots_plan": "Счётчик замен",
    "academic": "Учебные таблицы",
    "bench": "Открытые бенчмарки",
    "civic": "Реестры США",
    "world": "Канада, опросы и спорт",
    "academic_plan": "Отбор учебных таблиц",
    "bench_plan": "Отбор бенчмарков",
    "civic_plan": "Первая волна реестров",
    "civic_second": "Вторая волна реестров",
    "world_plan": "Канадские реестры",
    "polls_plan": "Опросы и матчи",
}
PAGES = {
    (HERE / (k + ".md")).resolve(): (f"s{i:02}", v)
    for i, (k, v) in enumerate(PARTS.items(), 1)
}


def convert(path):
    def link(match):
        attr, url = match.groups()
        if url.startswith(("#", "https://", "http://")):
            return match.group()
        raw, _, anchor = url.partition("#")
        target = (path.parent / raw).resolve()
        assert target.exists(), str(target)
        if attr == "src":
            assert target.suffix == ".png"
            data = base64.b64encode(target.read_bytes()).decode("ascii")
            return f'src="data:image/png;base64,{data}"'
        if target in PAGES:
            return f'href="#{PAGES[target][0]}"'
        return f'href="../../{target.relative_to(HERE.parents[1]).as_posix()}{("#" + anchor) if anchor else ""}"'

    page = pypandoc.convert_text(
        path.read_text(encoding="utf-8"),
        "html5",
        format="gfm+tex_math_dollars",
        extra_args=[
            "--mathml",
            "--wrap=none",
            "--syntax-highlighting=none",
            "--id-prefix=" + PAGES[path][0] + "-",
        ],
    )
    page = re.sub(r'(src|href)="([^"]+)"', link, page)
    return page.replace("<table>", '<div class="table"><table>').replace(
        "</table>", "</table></div>"
    )


def main():
    blocks, nav = [], []
    for path, (key, title) in PAGES.items():
        page = convert(path)
        header = f'<div class="chap">{key[1:]} · {title}</div>'
        blocks.append(
            f'<section id="{key}">{header}{page}<a class="up" href="#top">↑ К оглавлению</a></section>'
        )
        nav.append(f'<a href="#{key}"><b>{key[1:]}</b>{title}</a>')
    doc = f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>BoostPaths · 068 · Внешняя проверка BlendPairBoost</title><style>{CSS}</style></head>
<body id="top"><aside><div class="brand">BoostPaths</div>
<div class="meta">068 · декабрь 2026</div><nav>{"".join(nav)}</nav></aside>
<main>{"".join(blocks)}</main><script>{JS}</script></body></html>"""
    OUT.parent.mkdir(exist_ok=True, parents=True)
    OUT.write_text(doc, encoding="utf-8")
    print(OUT, doc.count("<math "), doc.count("<table"), doc.count("data:image/png"))


if __name__ == "__main__":
    main()
