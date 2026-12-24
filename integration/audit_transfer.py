"""Recount the fixed 005 transfer design through the pinned, offline EpistemeOS."""
import argparse
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from run_episteme import HERE, REVISION, cli, verify_bundle, write


PACK = "transfer_audit_v1"
QUESTION = ("Помогает ли информация о поддержке в листьях находить неустойчивые прогнозы "
            "при переносе диагностики на другую таблицу и другой алгоритм?")
SCOPE = ("Пересчёт по сохранённым прогнозам 005. Основное сравнение support и base измеряет "
         "добавочную ценность информации о листьях. Сопоставления full с support и permuted "
         "проверяют вклад порядка деревьев. Срезы внутри таблицы зависимы. Обучение и "
         "проверка отсутствия утечек выполняются в исходном эксперименте.")


def register(repo, temp):
    source = subprocess.check_output(["git", "-C", str(repo), "archive", "--format=zip",
                                      REVISION, "src/episteme"])
    with ZipFile(io.BytesIO(source)) as archive:
        archive.extractall(temp)
    sys.path.insert(0, str(Path(temp) / "src"))
    from episteme.domains import registry
    registry.PACKS[PACK] = PACK
    return registry.load_pack(PACK).pack_code_digest


def start(work, scores):
    if scores.name != "scores.csv" or not scores.is_file():
        raise ValueError("use the path to the completed scores.csv of experiment 005")
    config = dict(
        scope={"population": "96 fixed transfer cohorts", "phase": "post-hoc recount"},
        budget=dict(stages=1, attempts=2, model_calls=0, literature_calls=0,
                    wall_seconds=1800, operation_seconds=300),
        literature=[], candidates=[dict(
            label="transfer", pack_id=PACK, phase="exploratory",
            purpose="Recalculate added top-decile recall from leaf support and tree order.",
            parameters={}, host_inputs={}, capture_source=str(scores.parent.absolute()))])
    write(work / "config.json", config)
    (work / "question.md").write_text(QUESTION, encoding="utf-8")
    (work / "scope.md").write_text(SCOPE, encoding="utf-8")
    draft = cli(work, "research", "start", "--config", work / "config.json",
                "--hypothesis", work / "question.md")
    session = draft["session"]
    draft = cli(work, "research", "discuss", session, "--reply", work / "scope.md")
    cli(work, "research", "run", session, "--accept", draft["draft_revision"])
    return session


def audit(work, scores, pin):
    from episteme.store import Store
    session = start(work, scores) if scores else json.loads((work / "research-discuss.json").read_bytes())["session"]
    status = cli(work, "research", "status", session, log=bool(scores))
    stages = status["stage_results"]
    if (status["status"] != "closed" or len(stages) != 1
            or stages[0]["disposition"] != "criteria_met" or not stages[0]["claim"]):
        raise RuntimeError(f"expected a closed exploratory analysis, inspect {work}/research-status.json")
    check = cli(work, "pack", "verify", log=bool(scores))
    if check["status"] != "matched" or len(check["bindings"]) != 1 or len(check["analyses"]) != 1:
        raise RuntimeError("expected one verified binding and analysis")
    bundle = work / "bundle"
    if scores:
        cli(work, "research", "export", session, "--out", bundle)
    with Store(work / "store", read_only=True) as store, store.reading():
        event, = [e["payload"] for e in store.events() if e["kind"] == "pack_analysis"]
        report = json.loads(store.read(event["report"]))
    if event["pack_code_digest"] != pin or report["pack_id"] != PACK:
        raise ValueError("unexpected analysis pin")
    verify_bundle(bundle, session, check["snapshot_hash"],
                  {event["report"], report["details"]["scores_sha256"], pin})
    receipt = dict(episteme_revision=REVISION, session=session, pack=PACK, pack_sha256=pin,
                   verify=check["status"], analysis=event["report"], details=report["details"],
                   outcome=report["outcome"], scientific_validity=status["scientific_validity"],
                   fixture_provider=status["fixture_provider"], export_verified=True)
    if scores:
        write(work / "receipt.json", receipt)
    elif json.loads((work / "receipt.json").read_bytes()) != receipt:
        raise ValueError("saved receipt differs from verified analysis")
    print(json.dumps(receipt, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path, nargs="?")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=HERE.parents[1] / "EpistemeOS")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if bool(args.scores) == args.verify:
        parser.error("specify either scores.csv to start a new run or --verify for an existing run")
    if not args.verify:
        args.work.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=args.work, prefix="kernel-") as temp:
        audit(args.work, args.scores, register(args.repo, temp))


if __name__ == "__main__":
    main()
