"""Build the 067 report with local navigation, embedded charts and native MathML."""

import base64
import re
import sys
from pathlib import Path

import pypandoc

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "outputs" / "explore067" / "BoostPaths-067.html"
sys.path.insert(0, str(HERE.parent / "review-061"))
from reader import CSS, JS

PARTS = {
    "../067": "Выводы",
    "README": "Равный бюджет на 52 задачах",
    "model": "Устройство BlendPairBoost",
    "mech": "Проверка на новых историях",
    "width": "Зависимость от ширины",
    "shrink": "Сокращение шага",
    "target": "Отдельный шаг по паре",
    "linear": "Линейная поправка",
    "marginal": "Одиночный признак",
    "replay": "Разность двух путей",
    "source": "Резерв данных",
    "reproduce": "API и проверка",
    "../protocols/067": "Хронология",
    "transfer_plan": "План переноса",
    "mech_plan": "План проверки механизма",
    "width_plan": "План анализа ширины",
    "shrink_plan": "Проверка длины шага",
    "activation_plan": "Применимость на таблицах",
    "blend_plan": "Как объединить поправки",
    "target_plan": "План повторной подгонки",
    "linear_plan": "Сетка линейных моделей",
    "linear_guard_plan": "Комбинация двух поправок",
    "marginal_plan": "План смеси порогов",
    "marginal_extra_plan": "Поправка по остатку",
    "replay_plan": "План сравнения путей",
    "replay_route_plan": "Условный выбор пути",
    "source_candidates": "Поиск новых источников",
    "source_plan": "Условия допуска в резерв",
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
<title>BoostPaths · 067 · Бюджет и повторная подгонка</title><style>{CSS}</style></head>
<body id="top"><aside><div class="brand">BoostPaths</div>
<div class="meta">067 · декабрь 2026</div><nav>{"".join(nav)}</nav></aside>
<main>{"".join(blocks)}</main><script>{JS}</script></body></html>"""
    OUT.parent.mkdir(exist_ok=True, parents=True)
    OUT.write_text(doc, encoding="utf-8")
    print(OUT, doc.count("<math "), doc.count("<table"), doc.count("data:image/png"))


if __name__ == "__main__":
    main()
