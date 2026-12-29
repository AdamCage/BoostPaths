"""Build the 063 report with local navigation, embedded charts and native MathML."""

import base64
import re
import sys
from pathlib import Path

import pypandoc

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "outputs" / "pair063" / "BoostPaths-063.html"
sys.path.insert(0, str(HERE.parent / "review-061"))
from reader import CSS, JS

PARTS = {
    "../063": "Решение и план",
    "README": "Основные результаты",
    "theory": "Математика",
    "memory": "Правила повтора",
    "local": "Находки Gate",
    "bench": "Внешние соперники",
    "contrast": "Новые деления и 64 метки",
    "bench_curve": "Время до цели",
    "screen": "Отсечение пар",
    "reuse": "Гистограммы и точность",
    "reproduce": "API и воспроизведение",
    "../protocols/063": "Хронология",
    "plan": "Основной протокол",
    "bench_plan": "Подбор соперников",
    "extension_plan": "Устойчивость",
    "transfer_plan": "Перенос на симуляциях",
    "local_plan": "Поздние шаги",
    "selective_plan": "План 063b",
    "guard_plan": "План 063c",
    "median_plan": "План 063d",
    "screen_plan": "Полный словарь",
    "screen_chain_plan": "Поиск по расписанию",
    "screen_ceiling_plan": "Предел отсечения",
    "reuse_plan": "Квантизация",
    "reuse_stream_plan": "Второй замер",
    "bench_curve_plan": "План измерения времени",
    "bench_curve_amendment": "Фоновая загрузка",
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
<title>BoostPaths · 063 · Повторный поиск пары признаков</title><style>{CSS}</style></head>
<body id="top"><aside><div class="brand">BoostPaths</div>
<div class="meta">Эксперимент 063 · 28.12.2026</div><nav>{"".join(nav)}</nav></aside>
<main>{"".join(blocks)}</main><script>{JS}</script></body></html>"""
    OUT.parent.mkdir(exist_ok=True, parents=True)
    OUT.write_text(doc, encoding="utf-8")
    print(OUT, doc.count("<math "), doc.count("<table"), doc.count("data:image/png"))


if __name__ == "__main__":
    main()
