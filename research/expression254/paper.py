"""Typeset the five-page experiment brief from published aggregate data.

On Windows, run python -B research/expression254/paper.py --build.
Without --build, compare a fresh in-memory rendering with the archived PDF.
"""

import argparse
import csv
import re
from io import BytesIO
from pathlib import Path

from PIL import Image
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results/254"
OUT = ROOT / "output/pdf/ExpressionBoost.pdf"
FONTS = Path("C:/Windows/Fonts")
W, H = A4
L, R = 44, W - 44
WIDTH = R - L
INK, TEAL, PLUM, GRAY, GRID, TINT = map(
    HexColor, ("#162D40", "#006E62", "#674B9A", "#475E70", "#CBD9DF", "#EBF6F4")
)
MAIN = "local-4"
AXIS = "axis-local"
GLOBAL = "global-FE"
LIBS = ("catboost", "lightgbm", "xgboost")
BRANDS = dict(zip(LIBS, ("CatBoost", "LightGBM", "XGBoost")))
SOURCES = {
    "banknote": "Банкноты",
    "wine": "Качество вина",
    "wdbc": "Диагностика WDBC",
    "ionosphere": "Ионосфера",
    "donation": "Донорство крови",
    "credit": "Кредитные карты",
}
LAWS = {
    "ros": "Рентабельность",
    "product": "Произведение",
    "weak": "Слабые оси",
    "radial": "Окружность",
    "triple": "(a - b) / c",
    "prodtriple": "ab / c",
    "quad": "(a - b) / (c + d)",
    "segment": "Два сегмента",
    "noise": "Шум",
    "additive": "Аддитивный",
    "axis": "Один порог",
    "stress": "Особые значения",
    "permuted": "Перестановка",
}


def number(x, digits=4, signed=False):
    return format(float(x), ("+" if signed else "") + f".{digits}f").replace(".", ",")


def d(x):
    return number(x, 5, True)


def name(method):
    return (
        BRANDS[method[:-3]] + " + FE"
        if method.endswith("-FE") and method != GLOBAL
        else BRANDS.get(method, method)
    )


def rows(filename):
    with (DATA / filename).open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def index(table, fields):
    by_key = {tuple(row[k] for k in fields): row for row in table}
    if len(table) != len(by_key):
        raise ValueError(f"Duplicate key {fields}")
    return by_key


class Paper:
    def __init__(self):
        self.summary = index(
            rows("summary.csv"), ("panel", "source", "method", "regime")
        )
        self.contrasts = index(
            [r for r in rows("contrasts.csv") if r["candidate"] == MAIN],
            ("panel", "source", "control", "regime"),
        )
        self.figures = (DATA / "figures.md").read_text(encoding="utf-8")
        for key, filename in [
            ("Sans", "segoeui.ttf"),
            ("Bold", "segoeuib.ttf"),
            ("Serif", "georgia.ttf"),
            ("It", "georgiai.ttf"),
        ]:
            fm.registerFont(TTFont(key, str(FONTS / filename)))
        self.stream = BytesIO()
        self.c = Canvas(self.stream, pagesize=A4, invariant=1, pageCompression=1)
        self.c.setTitle("ExpressionBoost. Поиск формул при росте дерева")
        self.c.setAuthor("BoostPaths")
        self.c.setSubject(
            "Исследование 254. Локальные и глобальные выражения в бинарной классификации"
        )
        self.c.setCreator("BoostPaths / research/expression254/paper.py")

    def get(self, method=MAIN, regime="budget", source="all", panel="real"):
        return self.summary[panel, source, method, regime]

    def syn(self, law, method=MAIN, panel="synthetic", key="loss"):
        return float(self.get(method, "fixed", law, panel)[key])

    def contrast(self, method, regime="budget"):
        return self.contrasts["real", "all", method, regime]

    def passes(self, method):
        row = self.contrast(method)
        return (
            float(row["mean"]) <= -0.002
            and int(row["wins"]) > 3
            and float(row["loo_max"]) < 0
            and float(row["cpu_ratio"]) <= 1.5
        )

    def label(
        self, x, y, text, size=10, face="Sans", color=INK, align="left", url=None
    ):
        width = fm.stringWidth(text, face, size)
        if align == "right":
            x -= width
        elif align == "center":
            x -= width / 2
        if x < L - 0.1 or x + width > R + 0.1 or y > H - 20:
            raise ValueError((self.c.getPageNumber(), x, y, text))
        self.c.setFont(face, size)
        self.c.setFillColor(color)
        self.c.drawString(x, H - y, text)
        if url:
            self.c.linkURL(
                url, (x, H - y - 3, x + width, H - y + size), relative=0, thickness=0
            )
        return x + width

    def rule(self, y, x=L, end=R, color=GRID, weight=0.5):
        self.c.setLineWidth(weight)
        self.c.setStrokeColor(color)
        self.c.line(x, H - y, end, H - y)

    def page(self, title, section):
        n = self.c.getPageNumber()
        self.c.bookmarkPage(f"p{n}")
        self.c.addOutlineEntry(title, f"p{n}", 0, False)
        self.label(L, 32, "BOOSTPATHS    /    ИССЛЕДОВАНИЕ 254", 9, "Bold", TEAL)
        self.label(R, 32, section.upper(), 9, "Bold", GRAY, "right")
        self.rule(44, color=INK, weight=0.75)
        self.label(L, 80 if n != 1 else 90, title, 25 if n != 1 else 38, "Bold")
        self.y = 95 if n != 1 else 110

    def end(self):
        n = self.c.getPageNumber()
        if self.y > H - 46:
            raise ValueError(f"Page {n} too long, ends at {self.y:.1f}")
        print(f"Page {n}: {H - 46 - self.y:.1f} pt spare")
        self.rule(H - 43)
        self.label(
            L,
            H - 26,
            "ExpressionBoost    /    Материалы исследования",
            8.6,
            "Sans",
            TEAL,
            url="https://github.com/AdamCage/BoostPaths/blob/main/research/254.md",
        )
        self.label(R, H - 26, f"{n:02d}    /    05", 9, "Bold", GRAY, "right")
        self.c.showPage()

    def para(self, text, size=10.6, lead=15.4, face="Serif", color=INK, after=9):
        # Keep common short prepositions with the following word.
        text = re.sub(
            r"\b(в|В|у|У|с|С|к|К|из|на|На|по|По|до|за|о|от|а|и|И) ", r"\1§", text
        )
        line = ""
        for word in text.split(" "):
            extra = (line + " " + word).strip().replace("§", " ")
            if fm.stringWidth(extra, face, size) > WIDTH:
                self.label(L, self.y + size, line, size, face, color)
                self.y += lead
                line = word.replace("§", " ")
            else:
                line = extra
        if line:
            self.label(L, self.y + size, line, size, face, color)
            self.y += lead
        self.y += after

    def note(self, text, after=10):
        self.para(text, 9.3, 12.5, "Sans", GRAY, after)

    def h(self, text):
        self.label(L, self.y + 16, text, 14.2, "Bold")
        self.y += 25

    def equation(self, text):
        self.label(L + 10, self.y + 13, text, 12, "It", TEAL)
        self.y += 24

    def table(
        self, headers, data, widths, *, highlights=(), breaks=(), step=19, fs=9.7
    ):
        total = sum(widths)
        widths = [v * WIDTH / total for v in widths]
        self.rule(self.y, color=INK, weight=0.7)
        for i, row in enumerate([headers, *data]):
            hi = i > 0 and i - 1 in highlights
            if hi:
                self.c.setFillColor(TINT)
                self.c.rect(L, H - self.y - step, WIDTH, step, stroke=0, fill=1)
            if i - 1 in breaks:
                self.rule(self.y, color=GRAY, weight=0.6)
            x = L
            for j, (text, width) in enumerate(zip(row, widths, strict=True)):
                color = TEAL if hi else GRAY if i == 0 else INK
                size = min(fs, 9.3) if not i else fs
                face = "Bold" if not i or hi else "Sans"
                if fm.stringWidth(text, face, size) > width - 7:
                    raise ValueError(f"Cell too long {text}, width {width}")
                self.label(
                    x + 4 if not j else x + width - 4,
                    self.y + (step + 0.68 * size) / 2,
                    text,
                    size,
                    face,
                    color,
                    "right" if j else "left",
                )
                x += width
            self.y += step
            self.rule(
                self.y, color=GRAY if not i else GRID, weight=0.6 if not i else 0.35
            )
        self.y += 8

    def figure(self, file):
        path = DATA / file
        with Image.open(path) as im:
            h = im.height * WIDTH / im.width
        self.c.drawImage(
            str(path), L, H - self.y - h, width=WIDTH, height=h, mask="auto"
        )
        self.y += h + 7

    def forest(self):
        methods = (AXIS, GLOBAL, *LIBS)
        rows = [self.contrast(m) for m in methods]
        bound = 1.06 * max(abs(float(row[k])) for row in rows for k in ("lo", "hi"))
        start, end = L + 87, L + 272
        mid = (start + end) / 2

        def pos(x):
            return mid + float(x) * (end - start) / 2 / bound

        y = self.y
        for x, t, a in (
            (L, "Контроль", "left"),
            (start, "Лучше local-4", "left"),
            (end, "Лучше контроль", "right"),
            (R - 174, "Средняя", "right"),
            (R - 58, "95% интервал", "right"),
            (R, "В / Н / П", "right"),
        ):
            self.label(x, y + 10, t, 9, "Bold", GRAY, a)
        self.rule(y + 17, color=GRID)
        self.c.setStrokeColor(GRAY)
        self.c.setLineWidth(0.6)
        self.c.line(mid, H - y - 17, mid, H - y - 127)
        for i, (m, row) in enumerate(zip(methods, rows)):
            b = y + 28 + 22 * i
            col = TEAL if i < 2 else PLUM
            self.label(L, b + 3, name(m), 10, "Bold" if i < 2 else "Sans", INK)
            self.rule(b, pos(row["lo"]), pos(row["hi"]), col, 1.7)
            self.c.setFillColor(col)
            self.c.circle(pos(row["mean"]), H - b, 3.3, stroke=0, fill=1)
            self.label(R - 174, b + 3, d(row["mean"]), 9.9, "Bold", col, "right")
            interval = "[" + d(row["lo"]) + ",  " + d(row["hi"]) + "]"
            self.label(R - 58, b + 3, interval, 9.4, "Sans", INK, "right")
            self.label(
                R,
                b + 3,
                " / ".join(str(row[k]) for k in ("wins", "ties", "losses")),
                9.4,
                "Sans",
                INK,
                "right",
            )
        self.rule(y + 127)
        self.y = y + 135

    def overview(self):
        self.page("ExpressionBoost", "Итоги на шести источниках")
        self.label(
            L, 119, "Что даёт поиск формул внутри узла дерева", 19, "Serif", TEAL
        )
        self.y = 137
        ctrl = [self.contrast(m) for m in (AXIS, GLOBAL)]
        passed = [self.passes(m) for m in (AXIS, GLOBAL)]
        verdict = (
            "На шести задачах local-4 прошёл оба критерия продолжения."
            if all(passed)
            else "Общий критерий преимущества не выполнен."
        )
        self.para(
            f"{verdict} При общем лимите CPU разность средней Log Loss с осями "
            f"составила {d(ctrl[0]['mean'])}, с замороженными формулами {d(ctrl[1]['mean'])}. "
            "Интервал для осей включает ноль.",
            12.5,
            18.3,
            after=13,
        )
        self.h("Парная разность Log Loss при общем лимите CPU")
        self.forest()
        self.note(
            "Из потери local-4 вычитается потеря контроля. Точка показывает среднее, "
            "отрезок даёт 95% интервал по 20 000 бутстреп-выборок источников. "
            "Вертикаль отмечает ноль. В / Н / П обозначают победы, ничьи и поражения local-4."
        )
        self.h("Как меняется результат от задачи к задаче")
        data = []
        for source, label in [*SOURCES.items(), ("all", "Среднее")]:
            x, a, b = (
                float(self.get(m, source=source)["loss"]) for m in (MAIN, AXIS, GLOBAL)
            )
            data.append(
                [label, number(x, 5), number(a, 5), number(b, 5), d(x - a), d(x - b)]
            )
        self.table(
            ["Источник UCI", MAIN, AXIS, GLOBAL, "Δ к оси", "Δ к словарю"],
            data,
            [123, 64, 65, 66, 73, 78],
            highlights=[6],
            step=18.5,
        )
        self.note(
            "По каждому источнику усреднены три разбиения. Одинаковые профили оставляли вместе. "
            "У источников равные веса. На этой знакомой панели не заявляем значимости."
        )
        self.h("Условие продолжения, зафиксированное до теста")
        self.para(
            "Против обоих контролей требовались выигрыш от 0,002, хотя бы четыре победы, "
            "отрицательная средняя разность без любого источника и цена CPU до 1,5 цены контроля."
        )
        self.para(
            "При исключении целого источника средняя разность с осями лежала "
            f"от {d(ctrl[0]['loo_min'])} до {d(ctrl[0]['loo_max'])}, с global-FE "
            f"от {d(ctrl[1]['loo_min'])} до {d(ctrl[1]['loo_max'])}.",
            after=2,
        )
        deletion = index(rows("deletion.csv"), ("control", "dropped"))
        ax, fe = (
            number(deletion[m, "ionosphere-25402"]["mean"], 6, True)
            for m in (AXIS, GLOBAL)
        )
        self.h("Проверка чувствительности после просмотра теста")
        self.para(
            "Без одного разбиения ionosphere-25402 при весе источника 1/6 разность с осями "
            f"составит {ax}, с global-FE {fe}. В первом случае выигрыш ниже порога, "
            "во втором меняется знак.",
            after=0,
        )
        self.end()

    def method(self):
        self.page("Как дерево выбирает разрез", "Метод и предшественники")
        self.para(
            "При бинарной классификации каждый узел выбирает порог по одному полю, "
            "порог по формуле или остановку. Потомки получают свои строки и повторяют "
            "поиск независимо. Соседи могут выбрать разные операции, поля и пороги.",
            11.6,
            17,
        )
        self.h("Один шаг по логиту")
        self.para(
            "Как в исследовании 252, вероятности p = σ(F) и производные фиксируются "
            "на всё дерево. Начальный логит F₀ определяется долей класса в обучении. "
            "Для n обучающих строк используем"
        )
        self.equation(
            "γ = 0,05 / √n,       g = y - p - γ(F - F₀),       h = p(1 - p) + γ."
        )
        self.para(
            "Пусть G и H обозначают суммы g и h в узле. Справа их обозначим G₁ и H₁. "
            "Бит R равен единице при f(x) > t. Обе возможные ветви для неопределённых "
            "значений сравниваются на всех строках узла."
        )
        self.equation(
            "q = H₁ / H,       z = G₁ - qG,       V = Hq(1 - q),       b = z / (λ + V)."
        )
        self.para(
            "Столбец R - q ортогонален константе и всем разрезам предков при весах h. "
            "Поэтому к общему сдвигу G / (H + λ) в корне можно прибавлять b(R - q) "
            "в каждом узле пути. Удвоенный выигрыш квадратичной модели Q = zb. "
            "На темп обучения умножается вся сумма приращений."
        )
        self.h("От поля до четвёрки")
        self.para(
            "Для пар доступны a + b, a - b, |a - b|, ab, a / b и a² + b². В тройках сумму, разность "
            "или произведение делим на c. Для четвёрок берём (a + b) / (c + d) и (a - b) / (c + d)."
        )
        self.para(
            "В local-4 лимит на узел при достаточном числе полей составляет 24 пары, 12 троек "
            "и 12 четвёрок. На чётных попытках используем лучшие оси или расширяем одного "
            "из трёх лидеров предыдущего порядка. На нечётных выбираем поля напрямую."
        )
        self.para(
            "До 96 строк и 16 бинов нужны для отсева. У восьми лучших кандидатов "
            "порог заново выбирается по всему узлу, до 128 бинов. За формулу из k полей "
            "из Q вычитается 0,55 × (k - 1 + ln 49). В scaled-fee эта цена умножается на "
            "V / (λ + V), чтобы учесть меньший шумовой выигрыш в малых узлах. "
            "Обе поправки эвристические."
        )
        self.para(
            "При D > 0 правило P / D > t равносильно P > tD, при D < 0 требуется P < tD. "
            "Берём исходные величины. Пропуск, переполнение или |D| не выше допуска "
            "делают результат неопределённым. Допуск равен 1e-12 от максимума модуля "
            "поля на обучении. Для суммы двух полей допуски складываются."
        )
        self.h("Вклад в программу BoostPaths")
        self.para(
            "GeometryBoost уже выбирал в узлах проекции, произведения и радиусы "
            "на стандартизованных полях. Здесь сравниваем локальную арифметику "
            "в исходных единицах с замороженным словарём при одинаковой свободе роста. "
            "Гарантия CycleBoost при обмене меток не переносится на линию, пересекающую "
            "пороговую ячейку."
        )
        links = [
            (
                "Maes и др., ECML PKDD 2012",
                "https://orbi.uliege.be/bitstream/2268/130657/1/Maes2012Ecml.pdf",
                "Арифметика в узлах, в том числе в AdaBoost.MH.",
            ),
            (
                "Cherrier и др., ML4PS 2019",
                "https://ml4physicalsciences.github.io/2019/files/NeurIPS_ML4PS_2019_101.pdf",
                "Конструирование признаков в градиентном бустинге.",
            ),
            (
                "Zhang и др., ICML 2023",
                "https://proceedings.mlr.press/v202/zhang23ay.html",
                "OpenFE и глобальный отбор. В опыте реализован свой отбор.",
            ),
        ]
        for label, url, desc in links:
            self.label(L, self.y + 10, label, 9.1, "Bold", TEAL, url=url)
            self.label(L + 152, self.y + 10, desc, 9.1, "Sans", GRAY)
            self.y += 15
        self.end()

    def costs(self):
        self.page("Цена поиска и выбор модели", "Реальные данные")
        self.para(
            "При общем лимите все три библиотеки с готовыми формулами опередили local-4 "
            "по средней потере. Лучший результат на этой панели у XGBoost с формулами. "
            "Настройки выбраны по валидационной потере.",
            11.2,
            16.3,
        )
        table = []
        for m in (
            MAIN,
            AXIS,
            GLOBAL,
            "ratio-local",
            "local-2",
            "local-3",
            "shared-pool",
            "scaled-fee",
            *LIBS,
            *(k + "-FE" for k in LIBS),
        ):
            f, b = self.get(m, "fixed"), self.get(m)
            table.append(
                [
                    name(m),
                    number(f["loss"], 5),
                    number(f["cpu"], 3),
                    number(b["loss"], 5),
                    number(b["cpu"], 3),
                    number(b["attempts"], 1),
                    number(b["spent"], 3),
                ]
            )
        self.label(L, self.y + 14, "Метод", 10, "Bold", INK)
        self.label(L + 175, self.y + 14, "Одна настройка", 10, "Bold", INK, "center")
        self.label(L + 381, self.y + 14, "Общий лимит CPU", 10, "Bold", INK, "center")
        self.y += 21
        self.table(
            ["", "Log Loss", "CPU, с", "Log Loss", "CPU, с", "Попытки", "Всего, с"],
            table,
            [107, 69, 62, 69, 62, 66, 68],
            highlights=[0],
            breaks=[3, 8, 11],
            step=18.4,
        )
        self.note(
            "CPU включает подготовку, подбор формул, обучение и валидацию всех допустимых "
            "попыток. Столбец «Всего» добавляет первую вышедшую за лимит попытку. Её "
            "не допускают к выбору. Цены и число допущенных попыток усреднены по панели. "
            "FE означает добавление того же замороженного словаря."
        )
        self.h("Как сопоставлялись расходы")
        self.para(
            "После прогрева на модель выделен один поток. Лимит на разбиении равен 1,35 "
            "максимума CPU первых попыток. Число попыток свободное. Остановка через 24 шага "
            "без улучшения или на 96 деревьях могла скрыть поздние улучшения."
        )
        self.para(
            "В первой настройке local-4 использованы глубина 6, минимум 8 строк в листе, "
            "темп 0,10 и λ = 6. В global-FE до 24 формул отбираются по трём внутренним "
            "разбиениям обучения. В shared-pool на одно дерево фиксируются финалисты "
            "корня. Оба режима заново ищут порог в каждом узле."
        )
        a, g = (self.contrast(m, "fixed") for m in (AXIS, GLOBAL))
        b, c = (self.contrast(m) for m in (AXIS, GLOBAL))
        self.para(
            f"Отношение средних затрат local-4 к затратам осей и global-FE соответственно "
            f"равно {number(a['cpu_ratio'], 2)} и {number(g['cpu_ratio'], 2)} при одной настройке, "
            f"{number(b['cpu_ratio'], 2)} и {number(c['cpu_ratio'], 2)} при общем лимите."
        )
        self.h("Какую часть выигрыша дают старшие порядки")
        delta = self.contrast("local-2")
        pool = self.contrast("shared-pool")
        self.para(
            f"При общем лимите разность local-4 с local-2 равна {number(delta['mean'], 6, True)}. "
            f"Относительно shared-pool она равна {d(pool['mean'])}. Дополнительная польза "
            "троек, четвёрок и обновления формул в каждом узле пока не установлена."
        )
        values = [
            number(self.get(k, "fixed")["loss"], 5)
            for k in ("geometry", "axis", "common", "cycle")
        ]
        self.note(
            f"Исторические ориентиры при одной настройке дали {values[0]} для GeometryBoost, "
            f"{values[1]} для axis, {values[2]} для common и {values[3]} для CycleBoost. "
            "Эти архитектуры не изолируют эффект формул.",
            after=0,
        )
        self.end()

    def margins(self):
        self.page("Законы с известной вероятностью", "Синтетические данные")
        self.figure("ros.png")
        selection = self.figures.split("## Рентабельность")[1].split("## Соседние")[0]
        expr, cut = re.findall(r"`(x\[\d+\]/x\[\d+\]) > ([^`]+)`", selection)[-1]
        self.note(
            f"В выбранном узле {expr} > {number(cut, 6)}. Цвет обозначает маршрут, "
            "точки сгруппированы по ячейкам плоскости. Справа обе оси поделены на 10 000. "
            "Распределение маржи осталось прежним. Пример выбран по структуре дерева."
        )
        self.h("Ожидаемая Log Loss по каждому закону")
        methods = (AXIS, "ratio-local", "local-2", "local-3", MAIN, GLOBAL, "oracle")
        data = []
        for law, label in LAWS.items():
            vals = [
                number(self.syn(law, m))
                if ("synthetic", law, m, "fixed") in self.summary
                else "-"
                for m in methods
            ]
            data.append([label, *vals])
        self.table(
            ["Закон", *methods],
            data,
            [105, 56, 61, 53, 53, 53, 62, 54],
            breaks=[4, 7, 8],
            highlights=[0, 7],
            step=16.5,
            fs=9.4,
        )
        self.note(
            "Одна настройка, 20 полей, 10 общих семян на закон. Обучение на 1 200 строках, "
            "валидация на 400, тест на 1 200. Oracle получает правильные выражения без "
            "порогов. Прочерк означает отсутствие выделенной границы. Неудачные поиски "
            "включены в среднее."
        )
        self.para(
            "При смене масштаба выручки потеря составила "
            f"{number(self.syn('ros', key='shift'))} у local-4, "
            f"{number(self.syn('ros', AXIS, key='shift'))} у осей и "
            f"{number(self.syn('ros', GLOBAL, key='shift'))} у global-FE. "
            "Преимущество перед осями сохраняется, хотя глобальный словарь точнее. "
            "Реальные кредитные данные не содержат прибыли и выручки. "
            "Вывод о рентабельности ограничен синтетикой.",
            after=0,
        )
        self.end()

    def mechanism(self):
        self.page("Где теряется верная формула", "Анализ механизма")
        self.figure("siblings.png")
        desc = self.figures.split("## Соседние разрезы")[1]
        if "local-2 " not in desc or "(R, обучение" not in desc:
            raise ValueError("Check the selected sibling example before publishing.")
        self.note(
            "В примере local-2 сам нашёл сегмент в правом потомке корня. Число n относится "
            "к обучению. Обе формулы используют верные поля, но порог произведения "
            "отрицателен при истинном +0,05. Пример выбран после обучения."
        )
        self.h("Сколько из десяти моделей нашли точное выражение")
        hit = index(
            rows("hit_rates.csv"), ("panel", "source", "regime", "method", "target")
        )
        data = []
        for law, j, label in [
            ("ros", 0, "P / R"),
            ("triple", 0, "(a - b) / c"),
            ("prodtriple", 0, "ab / c"),
            ("quad", 0, "(a - b) / (c + d)"),
            ("segment", 0, "Сегмент 0, P / R"),
            ("segment", 1, "Сегмент 1, ab"),
        ]:

            def counts(panel, law=law, j=j):
                row = hit[panel, law, "fixed", MAIN, str(j)]
                if int(row["n"]) != 10:
                    raise ValueError(f"Wrong sample count for {law}")
                return [
                    str(round(10 * float(row[k])))
                    for k in ("proposed", "screened", "won")
                ]

            small = counts("small")[-1] if law != "ros" else "-"
            data.append([label, *counts("synthetic"), small])
        self.table(
            ["Цель", "Предложили", "В финале", "Выбрали", "Выбрали, мало полей"],
            data,
            [125, 85, 78, 78, 122],
            breaks=[4],
            step=17.2,
        )
        self.note(
            "В таблице local-4. Первые три счётчика относятся к 20 полям. Достаточно одного "
            "совпадения операции и полей в любом узле сохранённых деревьев. Последний "
            "столбец использует 4 поля, для сегментов 5. Прочерк означает отсутствие малого опыта."
        )
        seg = hit["synthetic", "segment", "fixed", MAIN, "0"]
        self.para(
            f"На 20 полях local-4 выбирал сегмент в корне в среднем в "
            f"{number(float(seg['root_hits']) * 100, 2)}% деревьев. Заданный корень уменьшил "
            f"потерю с {number(self.syn('segment'))} до {number(self.syn('segment', 'forced'))}. "
            f"С подсказкой формул без порогов потеря составила {number(self.syn('segment', 'oracle'))}."
        )
        self.h("Следующая проверка")
        primary = self.passes(AXIS) and self.passes(GLOBAL)
        next_step = (
            "Нужна новая панель с зафиксированным local-4, контролями local-2 и shared-pool "
            "и тремя библиотеками на тех же двух наборах входов."
            if primary
            else "Следующий опыт должен сравнить отбор пар с исходным поиском до четвёртого "
            "порядка при одной цене CPU и фиксированном глобальном контроле."
        )
        self.para(
            "На 20 полях есть 4 845 наборов из четырёх полей. Правильная четвёрка "
            "победила в трёх повторах из десяти. На реальных данных исключение одного "
            "разбиения после теста изменило знак разности с global-FE (стр. 1). "
            + next_step,
            after=0,
        )
        self.end()

    def render(self):
        self.overview()
        self.method()
        self.costs()
        self.margins()
        self.mechanism()
        self.c.save()
        return self.stream.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    blob = Paper().render()
    if args.build:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_bytes(blob)
    if OUT.read_bytes() != blob:
        raise ValueError("The PDF differs from the computed brief.")
    print("Verified", OUT)


if __name__ == "__main__":
    main()
