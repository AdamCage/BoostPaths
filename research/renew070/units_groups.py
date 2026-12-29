"""Source and theme mapping for 070. No import of data or model estimates."""

import csv
import json
import runpy
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent

# name, rationale, transfer tasks, pilot tasks.
BLOCKS = [
    (
        "product",
        "Классификация товаров по характеристикам модели или каталога",
        "cars04 lego dresses",
        "cars",
    ),
    (
        "housing",
        "Разные местные выборки домов и их физических характеристик",
        "ames windsor saratoga",
        "",
    ),
    (
        "wildlife_field",
        "Полевые наблюдения животных и участков обитания",
        "hawks gunnels penguins portal",
        "abalone",
    ),
    (
        "plant_field",
        "Характеристики и состояние растений по наблюдениям и снимкам",
        "pines wilt",
        "rice drybean raisin mushroom",
    ),
    (
        "health",
        "Индивидуальные клинические наблюдения, общая тема при разных когортах",
        "pima",
        "wdbc haberman mammography donation liver thoracic retinopathy failure diabetes thyroid cleveland colic spectf ctg vertebral kidney hcv glioma ljubljana dermatology indo_rct",
    ),
    ("claims", "Записи о травмах и страховых требованиях", "injury autobi", "datacar"),
    (
        "credit",
        "Анкета клиента и решение по кредиту или последующий риск",
        "creditcard",
        "approval taiwan hmda",
    ),
    (
        "work",
        "Отдельные обследования и эксперименты по занятости",
        "jtrain2 jobs",
        "swisslabor psid1976 benefits",
    ),
    (
        "response",
        "Отклик на предложение или сбор средств",
        "charity crowdfund",
        "shoppers coupon caravan wholesale",
    ),
    (
        "service",
        "События обслуживания, заявки и бронирования",
        "hotel itsupport",
        "churn",
    ),
    (
        "digital",
        "Признаки цифровых сообщений и интернет-объектов",
        "email12 adgeom",
        "spam phishing",
    ),
    (
        "media",
        "Публикации, материалы СМИ и культурные произведения",
        "bechdel sports fbpaid",
        "",
    ),
    (
        "education",
        "Учащиеся, преподаватели и организации образования",
        "caschools placement distance econmath cps laarts calcprof school76 profdisc phdpub wikihe oulad",
        "dropout student college",
    ),
    (
        "population",
        "Социальные опросы, переписи и характеристики домохозяйств",
        "botswana wvsdegree beps97 slid94 usc90 laptop23",
        "adult cmc nhanes healthinsurance smokeban smoking k401ksubs wells",
    ),
    (
        "polls",
        "Мнения и поведение в анкетах, включая пять опросов FiveThirtyEight",
        "cowles flying pulse weather friends15 filmfan comma",
        "votes",
    ),
    (
        "industry",
        "Состояние оборудования, процессы производства и производственный риск",
        "secom steel scania seismic",
        "bands maintenance",
    ),
    (
        "physical",
        "Физический сигнал и измеренные характеристики событий",
        "miniboone",
        "magic ionosphere pulsar sonar",
    ),
    ("company", "Банкротство компаний по финансовым показателям", "poland twbank", ""),
    ("games", "Матчи и их исходы, включая киберспорт", "dota nflot", "tictactoe chess"),
    ("traffic", "Дорожные происшествия в разных юрисдикциях", "roads23 brcrash", ""),
    (
        "airfields",
        "Инфраструктура аэропортов по объединённым справочникам",
        "airports",
        "",
    ),
    (
        "energy",
        "Учёт электротранспорта и энергетического оборудования",
        "waev ctess",
        "grid",
    ),
    ("justice", "Повторный арест участников одного исследования", "rossi", ""),
    (
        "chemical",
        "Свойства материалов и химических соединений",
        "biodeg",
        "glass concrete",
    ),
    ("online", "Опросы пользователей интернета и разработчиков", "gvu97 so2019", ""),
    ("atmosphere", "Измерения качества воздуха", "ozone8", ""),
    (
        "parks",
        "Парки и городская среда, включая перепись белок в Нью-Йорке",
        "kakadu nygarden nyshore squirrels",
        "",
    ),
    (
        "plants",
        "Растения и древесные насаждения в рамках семейства 068 и городских реестров",
        "nytrees austree leafshape edfruit",
        "",
    ),
    ("wildlife", "Семейство полевых и охотничьих данных 068", "elephant nswild", ""),
    (
        "restaurants",
        "Характеристики заведений, торговых точек и пищевых услуг",
        "compown cosnap",
        "",
    ),
    ("labour", "Вакансии и отклики работодателей", "resumecall nyjobs", ""),
    ("water", "Инфраструктура водохранилищ Колорадо", "codam", ""),
    ("care", "Реестры поставщиков услуг по уходу за детьми", "cocare pacare", ""),
    (
        "municipal",
        "Опросы об использовании городского транспорта",
        "nyfare somtransit",
        "",
    ),
    (
        "buildings",
        "Здания, разрешения и жилищный фонд городов",
        "camperm nycrane nyhousing edgarage",
        "",
    ),
    (
        "streets",
        "Уличная инфраструктура и работы, включая три карты Виннипега",
        "winnipeg edwork wincycle winwalk",
        "",
    ),
    (
        "pilot_only",
        "Нет прямой тематической пары в данной разметке переноса",
        "",
        "balance optdigits auction",
    ),
]


def read(name):
    with (RESEARCH / name).open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def write(name, data):
    with (HERE / name).open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def inventory():
    return read("policy069/panel_stats.csv"), read("confirm068/prior.csv")[:67]


def assignments():
    transfer, pilot = inventory()
    lookup = {}
    registry = {r["task"] for r in transfer if r["registry"] == "1"}
    assert len(registry) == 17
    for theme, reason, outer, inner in BLOCKS:
        civil = bool(registry.intersection(outer.split()))
        for task in (outer + " " + inner).split():
            assert task not in lookup, task
            group = "civic_frame" if civil else theme
            link = ""
            if civil:
                if task in registry:
                    link = "Рамка реестров 068. "
                elif task in {"nytrees", "squirrels", "winnipeg"}:
                    link = "Общая городская география с реестрами 068. "
                elif task in {"camperm", "austree"}:
                    link = "Смежная муниципальная серия разрешений 066. "
                else:
                    link = "Присоединено через сохранённое семейство 068. "
            lookup[task] = (group, theme, link + reason, reason)
    for panel, pos in [(transfer, 2), (pilot, 3)]:
        expected = {r["task"] for r in panel}
        given = {name for spec in BLOCKS for name in spec[pos].split()}
        assert len(expected) == len(panel) and expected == given, (
            expected - given,
            given - expected,
        )
    for level in (0, 1):
        keep = defaultdict(set)
        for row in transfer:
            keep[row["family"]].add(lookup[row["task"]][level])
        assert len(keep) == 74 and all(len(x) == 1 for x in keep.values())
    return lookup


def sources():
    transfer, pilot = inventory()
    names = {r["task"] for r in transfer + pilot}
    catalog = defaultdict(list)

    def remember(task, manifest, label, digest):
        if task in names:
            assert len(bytes.fromhex(digest)) == 32, (task, digest)
            catalog[task].append((manifest, label, digest))

    path = "development-registry.csv"
    for r in read(path):
        remember(r["task"], path, r["source_id"], r["raw_sha256"])
    path = "maxbias/novel_sources.json"
    for r in json.loads((RESEARCH / path).read_text(encoding="utf-8")):
        remember(r["task"], path, "uci-" + str(r["id"]), r["sha256"])
    path = "auto064/public_sources.py"
    for spec in runpy.run_path(str(RESEARCH / path))["SOURCES"]:
        remember(spec.name, path, spec.pointer, spec.sha256)
    for stem, tasks in [
        (
            "further",
            "cars04 lego hawks ames windsor - pima pima injury creditcard autobi jtrain2 jobs charity",
        ),
        (
            "third",
            "pines - gunnels hotel email12 - bechdel saratoga caschools placement - distance econmath cowles botswana flying pulse",
        ),
    ]:
        path = f"auto064/{stem}_sources.csv"
        for r, task in zip(read(path), tasks.split(), strict=True):
            remember(task, path, r["source"], r["sha256"])
    for filename, key in [
        ("decision065/panel_sources", "source"),
        ("signal066/panel_sources", "source"),
        ("confirm068/academic_sources", "source"),
        ("confirm068/bench_sources", "source"),
        ("confirm068/civic_sources", "source"),
        ("confirm068/world_sources", "provider"),
        ("explore067/source_links", "author"),
    ]:
        path = filename + ".csv"
        for r in read(path):
            label = r[key]
            if filename == "confirm068/civic_sources":
                label += " / " + r["id"]
            remember(r["task"], path, label, r["sha256"])
    assert set(catalog) == names, (names - set(catalog), set(catalog) - names)
    return catalog


def tables():
    transfer, pilot = inventory()
    lookup = assignments()
    catalog = sources()
    result = []
    for r in transfer + pilot:
        k = r["task"]
        rows = catalog[k]
        group, theme, reason, _ = lookup[k]
        result.append(
            {
                "task": k,
                "panel": r.get("panel", "pilot"),
                "group": group,
                "theme": theme,
                "family69": r.get("family", ""),
                "source": " | ".join(x[1] for x in rows),
                "manifest": rows[0][0],
                "raw_sha256": "|".join(x[2] for x in rows),
                "reason": reason,
            }
        )
    return {
        "units_groups.csv": [
            {"task": r["task"], "group": r["group"], "reason": r["reason"]}
            for r in result[:98]
        ],
        "units_domains.csv": [
            {"task": r["task"], "group": r["theme"], "reason": lookup[r["task"]][3]}
            for r in result[:98]
        ],
        "units_sources.csv": result,
    }


if __name__ == "__main__":
    for output, rows in tables().items():
        write(output, rows)
        print(output, len(rows), len({r["group"] for r in rows}))
