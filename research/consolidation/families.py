"""Explicit grouping by the mathematical object being modified, not by paper title."""
from collections import Counter
import json

from .inventory import OUT, write


LINES = {
    "diagnosis": ("Наблюдения за путём и сдвигом", "diagnostic", "Путь Сложность Контекст Дрейф Шум Фазы Вклады".split()),
    "path": ("Штраф траектории и начальный логит", "estimator", ["Штраф пути","Инициализация"]),
    "split": ("Приоритет и порядок разрезов", "estimator", ["Приоритет"]),
    "symmetric": ("Симметричный поиск и коррекция максимума", "estimator", ["Поиск"]),
    "pairs": ("Повторный поиск пар", "estimator", ["Парный поиск"]),
    "mixture": ("Гибриды, веса путей и остановка", "estimator",
                ["Гибрид","Компактный гибрид","TailBoost","CompactBoostSix"]),
    "local": ("Локальная коррекция по сходству строк", "estimator", ["LocalPairBoost"]),
    "geometry": ("Геометрия непрямоугольных границ", "estimator", ["GeometryBoost"]),
    "table": ("Таблицы условий и совместная поправка", "estimator",
              ["PairedTableBoost","AdaptiveTableBoost","ConcentratedTableBoost","TableSnapshot",
               "PartitionTableBoost","BranchTableBoost","DuoTableBoost"]),
    "subtree": ("Ветвление и поддеревья", "estimator", ["ForkTableBoost","SubtreeBoost","MixedSubtreeBoost"]),
    "route": ("Проверка и согласование маршрутов", "estimator",
              ["RatioBoost","RouteEvidenceBoost","AlignedRouteBoost","FieldRouteBoost","GrowingRouteBoost",
               "ProjectedRouteBoost","SwitchRouteBoost","CompetingRouteBoost","ResidualRouteBoost"]),
    "scale": ("Масштаб пути и главные эффекты", "estimator", ["ScalePathBoost","MainEffectBoost"]),
    "condition": ("Словари взаимодействий", "estimator",
                  ["LatticePathBoost","CollisionPathBoost","ConditionalPathBoost","FeasiblePathBoost","ContextPathBoost"]),
    "refit": ("Переоценка листьев", "estimator", ["RefitPathBoost"]),
    "jump": ("Скачки на локально выбранных разбиениях", "estimator", ["Canopy","Центрированные скачки"]),
    "shared": ("Общий порог и локальное продолжение", "estimator", ["Общий порог"]),
    "formula": ("Локальные формулы", "estimator", ["Формулы"]),
    "matches": ("Таблицы совпадений и калибровка", "estimator", ["Таблицы совпадений","Калибровка"]),
}


def build():
    cards=[json.loads(line) for line in (OUT/"studies.jsonl").read_text(encoding="utf-8").splitlines()]
    result=[]
    for c in cards:
        if c["status"]!="reviewed":
            continue
        families=[k for k,(_,_,labels) in LINES.items() if c["family"] in labels]
        if len(families)!=1:
            raise ValueError(c["id"])
        k=families[0]
        title,role,_=LINES[k]
        result.append(dict(study=c["id"],line=k,object=title,kind=role,editorial=c["family"],
                           evidence=c["evidence_id"],basis=c["refs"][0]))
    if set(LINES)!={r["line"] for r in result} or len(result)!=264:
        raise ValueError("Incomplete partition")
    write(OUT/"research_families.csv",result)
    print(Counter(r["line"] for r in result))


if __name__=="__main__":
    build()
