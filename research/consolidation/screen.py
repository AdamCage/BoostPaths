"""Source-level long list, family graph and evidence cross-checks."""
from __future__ import annotations

import ast
import json
import re
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from .registry import OUT,ROOT,HERE,BASE,read_csv,write,get_records
from .inventory import git

# Editorial groups for the navigation graphic. More granular families stay in the cards.
LINES = [
    (1,20,"Траектории и чувствительность"),
    (21,59,"Штрафы, приоритеты, перенос"),
    (60,70,"Малые выборки и повторный поиск пар"),
    (71,109,"Гибриды, смеси и длина пути"),
    (110,164,"Геометрия и таблицы условий"),
    (165,209,"Маршрутизация и ветвление"),
    (210,242,"Масштаб, взаимодействия и переоценка"),
    (243,252,"Скачки и общие пороги"),
    (254,254,"Локальные выражения"),
    (255,265,"История полей и таблицы совпадений")]

ALTERNATIVES={
    "CalibratedSymmetricBoost":"060 сохраняет ядро SymmetricBoost с общей калибровкой. Исторический профиль использует три дополнительных OOF-подгонки.",
    "DirectionBoost":"060. Штраф расхождения пилотов не опередил базовую симметричную модель.",
    "CalibratedDirectionBoost":"060. См. контроль SymmetricBoost и широкую неопределённость против CatBoost.",
    "SearchBoost":"060. Адаптивный поиск уступил фиксированному по средней. Базовый путь 060 и коррекция 061 измеряются независимо.",
    "PulseBoost":"090. Преимущество по средней сменилось на четырёх крупных выборках 092. В пилоте поколения оставлена переносимая шестёрка Compact.",
    "CompactBoost":"090 расширяет две траектории до шести. Первые две имеют смысл как обратная абляция.",
    "GeometryBoostSix":"113. Альтернативы осевым границам отдельно в 110 и 254, в шестёрке отобран 131 с независимой проверкой.",
    "ConcentratedTableBoost":"142–154. Три повтора для концентрации, нет явного прироста Log Loss к среднему тех же запусков.",
    "LadderForkBoost":"172–174. Зависимость от горизонта и переобучения CatBoost. Сохраняем более позднюю проверенную ветвь 198/203.",
    "MixedSubtreeBoost":"182. Правило 181 не повторило первичную цель. У half в 185 нет независимого подтверждения.",
    "TemplateBoost":"250. Однократная локальная замена хуже общего правила по средней.",
    "CornerVote":"251. Равномерная смесь и Дирихле лучше по средней при тех же обучениях.",
    "PooledBoost":"248–249. Покрывается ветвью shared, локальные исключения проверяются отдельно.",
    "EnergyBoost":"255. Без штрафа ниже потеря. Нужна проверка при одинаковых представлениях.",
    "OffsetBoost":"256. Среднее уступило нативному CatBoost. Механизм вошёл в линию 257–262.",
    "LoomBoost":"258. Перенос против нативного CatBoost не прошёл ни на одной из пяти задач.",
    "SieveBoostEnsemble":"259. Нет общего результата к нативным библиотекам, критическая зависимость от Whisky.",
    "CrestBoost":"260. Оплата объяснений ухудшила 22 из 23. loss проверять отдельно от базиса 261.",
    "ProfileBoost":"265. Проигрыш after и прямому defer. Табличный коэффициент зависит от пяти дополнительных групповых подгонок.",
    "CanopyBoost":"244. Выигрыш 243 при коротком лимите исчез. Оси оставлены как прямой контроль.",
    "GuardBoost":"247. Равномерная смесь проще и лучше в среднем.",
    "LocalPairBoost":"107–108. Хранение исходных строк и остатков и потеря качества на пространственном переносе.",
    "CohortBoost":"264. Повторные объекты и специальная единица взвешивания, отдельная проверка.",
}


def longlist():
    studies=get_records()
    candidates=json.loads((HERE/"candidates.json").read_bytes())["candidates"]
    per_class=defaultdict(list)
    for r in candidates:
        per_class[r["source"].split(".")[-1]].append(r)
    changes={r["path"]:r["commits"].split() for r in read_csv(OUT/"changes.csv")}
    history={r["commit"]:r["ids"] for r in read_csv(OUT/"history.csv")}
    rows=[]
    for f in read_csv(OUT/"tree.csv"):
        path=f["path"]
        if not path.startswith("src/boostpaths/") or not path.endswith(".py"):
            continue
        tree=ast.parse((ROOT/path).read_text(encoding="utf-8-sig"))
        for c in tree.body:
            if not isinstance(c,ast.ClassDef):
                continue
            functions={a.name:a for a in c.body if isinstance(a,ast.FunctionDef)}
            if "fit" not in functions and "Boost" not in c.name:
                continue
            first=changes[path][-1]
            named=[s for s in studies if any(c.name in value for value in (s["api"],*s["methods"]))]
            keys=per_class[c.name]
            lines=" ".join(s["id"] for s in named)
            reason=ALTERNATIVES.get(c.name)
            if any(k["eligible"] for k in keys):
                status="eligible"
                reason="Общий турнир. Основание в SHORTLIST.md, адаптации в candidates.json."
            elif keys:
                status="specialized" if any(k["group"]=="non-temporal" for k in keys) else "eligible"
                reason=reason or ("Нужны три взаимодополнительные части, нет хронологической версии." if status=="specialized"
                    else "Проверен в пилоте. Ближайший представитель и основание сокращения семейства в SHORTLIST.md.")
            elif c.name in {"BranchTableBoost","AdaptiveTableBase","TableSnapshot","AdaptiveSplitBoost","Booster",
                            "Basis","Projections","Linear","RankSmoother","WeightedRanks","StumpControl"} or c.name.endswith("Path"):
                status="diagnostic"
                reason=reason or "Вспомогательный блок либо одиночная траектория. Общая процедура требует внешней сборки."
            elif c.name in ("StreamedTableBoost","RacingTableBoost","SplitAveragedBoost"):
                status="duplicate"
                reason="Вариант исполнения или агрегации в имеющейся линии. Весь алгоритм заново не номинируется."
            elif c.name in ("LocalPairBoost","CohortBoost","PriorityBooster","TransferSplitBoost",
                            "SequentialPhaseBoost","LocalPhaseBoost","LocalPrefixBoost"):
                status="specialized"
                reason=reason or "Специальное вмешательство в процедуру обучения. Проверка механизма отдельно от общего турнира."
            else:
                status="eligible"
                reason=reason or (named[-1]["decision"]+" "+named[-1]["limit"] if named else
                    "Вариант без отдельной подтверждающей карточки. Оставлен для проверки внутри родительской серии.")
            rows.append(dict(symbol=c.name,file=path,line=c.lineno,first_file_commit=first,
                file_block=history[first],studies=lines,status=status,reason=reason,
                entered=" ".join(k["id"] for k in keys),fit=ast.unparse(functions["fit"].args) if "fit" in functions else "inherited / helper"))
    rows.append(dict(symbol="BranchBoost",file="",line="",first_file_commit="",file_block="253",
        studies="253",status="unavailable",reason="Нет отслеживаемой реализации в срезе.",entered="",fit=""))
    write(OUT/"longlist.csv",rows)
    return rows


def evidence():
    cards=get_records()
    candidates={60,61,70,85,90,110,118,131,136,143,165,198,201,203,212,230,231,237,238,
                245,248,249,250,252,253,254,255,256,257,258,259,260,261,262,263,264,265}
    strong={int(c["id"]) for c in cards if any(p[0]=="contradicts" for p in c["links"])
            or re.search("подтвержд|превосход|прош[ёе]л|лучши[йм]|провал",c["result"],re.I)}
    # Additional fixed subsample across the whole history, independent of status.
    stratified={i for i in range(3,266,10)}
    samples=candidates|strong|stratified
    tree={r["path"]:r["git_blob"] for r in read_csv(OUT/"tree.csv")}
    joined=defaultdict(list)
    for c in cards:
        for s in c["refs"]:
            path,n=s.rsplit(":",1)
            joined[path].append((c["id"],int(n)))
    rows=[]
    for path,refs in sorted(joined.items()):
        import hashlib
        b=(ROOT/path).read_bytes()
        def blob(z):
            return hashlib.sha1(b"blob "+str(len(z)).encode()+b"\0"+z).hexdigest()
        if blob(b)!=tree[path] and blob(b.replace(b"\r\n",b"\n"))!=tree[path]:
            # Git checkout filters can differ. Always check against the actual snapshot.
            if git("rev-parse",BASE+":"+path).strip()!=tree[path]:
                raise ValueError(f"Different blob {path}")
            if git("hash-object",path).strip()!=tree[path]:
                raise ValueError(f"Working copy changed {path}")
        lines=b.split(b"\n")
        for study,n in refs:
            if n>len(lines) or n<1:
                raise ValueError(f"Missing line {study} {path}:{n}")
            rows.append(dict(study=study,reference=f"{path}:{n}",blob=tree[path],
                             line_sha256=sha256(lines[n-1].rstrip(b"\r")).hexdigest()))
    write(OUT/"pointers.csv",rows)
    write(OUT/"second_pass.csv",(
        dict(study=c["id"],candidate=int(c["id"]) in candidates,challenge=int(c["id"]) in strong,
             systematic=int(c["id"]) in stratified,pointers=len(c["refs"]),status=c["status"],
             question=c["mechanism"],claim=c["result"],caveat=c["limit"]) for c in cards if int(c["id"]) in samples))
    return len(rows),len(samples)


if __name__=="__main__":
    print("Symbols",Counter(r["status"] for r in longlist()))
    print("Pointers and second pass",evidence())



def numbers():
    """Locate every decimal of >=3 places in the historical outcome field, without guessing."""
    result=[]
    for c in get_records():
        values=list(dict.fromkeys(re.findall(r"(?<!\d)\d+[.,]\d{3,}",c["result"])))
        if not values:
            continue
        lines={}
        refs=defaultdict(list)
        for ref in c["refs"]:
            path,s=ref.rsplit(":",1)
            refs[path].append(int(s))
            if path not in lines and (ROOT/path).stat().st_size<1600000:
                lines[path]=(ROOT/path).read_text(encoding="utf-8-sig").replace(",",".").replace("{.}",".").splitlines()
        for value in values:
            text=value.replace(",",".")
            hits=[(i not in refs[p],p,i) for p,ls in lines.items() for i,line in enumerate(ls,1) if text in line]
            if not hits:
                raise ValueError(f"{c['id']} Unlocated decimal {value}")
            extra,p,i=min(hits)
            result.append(dict(study=c["id"],display=value,location=f"{p}:{i}",origin="historical",
                               exact_card_line=not extra))
    write(OUT/"numbers.csv",result)
    return len(result)


if __name__=="__main__":
    print("Decimals",numbers())

