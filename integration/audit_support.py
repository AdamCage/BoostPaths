"""Audit recall gains in the synthetic credit support study using offline EpistemeOS."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from run_episteme import HERE, REVISION, cli, verify_bundle, write


PACK = "support_audit_v1"
QUESTION = ("Как меняется полнота выявления крупных ошибок вероятности при учёте истории сумм "
            "после добавления девяти повышенных запросов в сценарии дополнительного роста риска?")
SCOPE = ("Повторный расчёт по сохранённым результатам. Сравнения парные в пределах повтора. "
         "Роли детерминированы. Аудит ограничен арифметикой и полнотой предоставленных "
         "таблиц. Обучение и проверка обобщающей способности остаются за пределами аудита.")


def register(repo, temp):
    source = subprocess.check_output(["git", "-C", str(repo), "archive", "--format=zip",
                                      REVISION, "src/episteme"])
    with ZipFile(io.BytesIO(source)) as archive:
        archive.extractall(temp)
    sys.path.insert(0, str(Path(temp) / "src"))
    from episteme.domains import registry
    registry.PACKS[PACK] = PACK
    return registry.load_pack(PACK).pack_code_digest


def start(work, root):
    config = dict(
        scope={"population": "Paired simulated credit panels with expanded limits", "phase": "post-hoc recount"},
        budget=dict(stages=1, attempts=2, model_calls=0, literature_calls=0,
                    wall_seconds=1800, operation_seconds=300),
        literature=[], candidates=[dict(
            label="support", pack_id=PACK, phase="exploratory",
            purpose="Recalculate paired top-decile recall gains from intersection counts.",
            parameters={}, host_inputs={}, capture_source=str(root.resolve()))])
    write(work / "config.json", config)
    (work / "question.md").write_text(QUESTION, encoding="utf-8")
    (work / "scope.md").write_text(SCOPE, encoding="utf-8")
    draft = cli(work, "research", "start", "--config", work / "config.json",
                "--hypothesis", work / "question.md")
    session = draft["session"]
    draft = cli(work, "research", "discuss", session, "--reply", work / "scope.md")
    cli(work, "research", "run", session, "--accept", draft["draft_revision"])
    return session


def audit(work, root, pin, verify):
    from episteme.store import Store
    if verify:
        session = json.loads((work / "research-discuss.json").read_bytes())["session"]
    else:
        session = start(work, root)
    status = cli(work, "research", "status", session, log=not verify)
    stages = status["stage_results"]
    if (status["status"] != "closed" or len(stages) != 1
            or stages[0]["disposition"] != "criteria_met" or not stages[0]["claim"]):
        raise RuntimeError(f"expected a closed exploratory analysis, inspect {work}/research-status.json")
    check = cli(work, "pack", "verify", log=not verify)
    if check["status"] != "matched" or len(check["bindings"]) != 1 or len(check["analyses"]) != 1:
        raise RuntimeError("expected one verified binding and analysis")
    bundle = work / "bundle"
    if not verify:
        cli(work, "research", "export", session, "--out", bundle)
    with Store(work / "store", read_only=True) as store, store.reading():
        event, = [e["payload"] for e in store.events() if e["kind"] == "pack_analysis"]
        report = json.loads(store.read(event["report"]))
    if event["pack_code_digest"] != pin or report["pack_id"] != PACK:
        raise ValueError("unexpected analysis pin")
    inputs = report["details"]["files"]
    verify_bundle(bundle, session, check["snapshot_hash"], {event["report"], pin, *inputs.values()})
    if root is not None:
        for name, digest in inputs.items():
            path = root / name
            if (not path.is_file() or path.is_symlink() or path.resolve().parent != root.resolve()
                    or sha256(path.read_bytes()).hexdigest() != digest):
                raise ValueError(f"{name} differs from stored inputs")
    receipt = dict(episteme_revision=REVISION, session=session, pack=PACK, pack_sha256=pin,
                   verify=check["status"], analysis=event["report"], details=report["details"],
                   outcome=report["outcome"], scientific_validity=status["scientific_validity"],
                   fixture_provider=status["fixture_provider"], export_verified=True)
    if not verify:
        write(work / "receipt.json", receipt)
    elif json.loads((work / "receipt.json").read_bytes()) != receipt:
        raise ValueError("saved receipt differs from verified analysis")
    print(json.dumps(receipt, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", help="results/015/metrics.csv, optional for --verify")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=HERE.parents[1] / "EpistemeOS")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.source is not None and (args.source.name != "metrics.csv" or not args.source.is_file()):
        parser.error("expected the path to metrics.csv")
    if not args.verify:
        if not args.source:
            parser.error("provide the path to metrics.csv for a new analysis")
        args.work.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=args.work, prefix="kernel-") as temp:
        root = args.source.parent if args.source else None
        audit(args.work, root, register(args.repo, temp), args.verify)


if __name__ == "__main__":
    main()
