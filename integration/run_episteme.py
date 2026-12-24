"""Replay an already computed experiment with a pinned offline EpistemeOS."""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


REVISION = "98bfdde732a2122796313b62c6d8ecbeb532a92d"
PACK = "boosting_trajectories_v1"
HERE = Path(__file__).resolve().parent


def register(repo, temp):
    # Isolated Python child processes can create __pycache__ irrespective of -B.
    # Run only the pinned Git object in a temporary directory, never the worktree.
    data = subprocess.check_output(["git", "-C", str(repo), "archive", "--format=zip",
                                    REVISION, "src/episteme"])
    with ZipFile(io.BytesIO(data)) as archive:
        archive.extractall(temp)
    sys.path[:0] = [str(Path(temp) / "src"), str(HERE)]
    from episteme.domains import registry
    registry.PACKS[PACK] = PACK
    return registry.load_pack(PACK).pack_code_digest


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def cli(work, *args, log=True):
    from episteme.cli import main
    output = io.StringIO()
    with redirect_stdout(output):
        code = main([str(a) for a in (*args, "--root", work / "store")])
    if code:
        raise RuntimeError(f"episteme {args[0]} {args[1]} failed: {output.getvalue()}")
    result = json.loads(output.getvalue())
    if log:
        write(work / f"{args[0]}-{args[1]}.json", result)
    return result


def configure(work, scores):
    if scores.name != "scores.csv" or not scores.is_file():
        raise ValueError("use the path to the completed scores.csv")
    config = dict(
        scope={"population": "All supplied upstream test cohorts", "phase": "post-hoc recount"},
        budget=dict(stages=1, attempts=2, model_calls=0, literature_calls=0,
                    wall_seconds=1800, operation_seconds=300),
        literature=[], candidates=[dict(
            label="trajectory-order", pack_id=PACK, phase="exploratory",
            purpose="Recalculate paired gains with an order-permutation control.",
            parameters={}, host_inputs={}, capture_source=str(scores.parent.absolute()))])
    write(work / "config.json", config)
    draft = cli(work, "research", "start", "--config", work / "config.json",
                "--hypothesis", HERE / "hypothesis.md")
    draft = cli(work, "research", "discuss", draft["session"], "--reply", HERE / "scope.md")
    return draft["session"], draft["draft_revision"]


def verify_bundle(bundle, session, graph_head, expected):
    manifest = json.loads((bundle / "manifest.json").read_bytes())
    if manifest["session"] != session or manifest["graph_head"] != graph_head:
        raise ValueError("session or evidence graph mismatch in export")
    paths = {f.relative_to(bundle).as_posix() for f in bundle.rglob("*") if f.is_file()}
    declared = {r["path"] for r in manifest["files"]}
    if (paths != declared | {"manifest.json"} or len(declared) != len(manifest["files"])
            or not {"research.json", "manuscript.md", "events.jsonl", "receipts.jsonl"} <= declared
            or not {"artifacts/" + key for key in expected} <= declared):
        raise ValueError("incomplete export or unexpected files")
    for row in manifest["files"]:
        path = bundle / row["path"]
        if not path.resolve().is_relative_to(bundle.resolve()):
            raise ValueError("file escapes exported bundle")
        data = path.read_bytes()
        if (len(data) != row["bytes"] or sha256(data).hexdigest() != row["sha256"]
                or (row["path"].startswith("artifacts/") and path.name != row["sha256"])):
            raise ValueError(f"invalid export member {row['path']}")


def audit(work, scores, pack_digest):
    if scores:
        session, rev = configure(work, scores)
        cli(work, "research", "run", session, "--accept", rev)
    else:
        session = json.loads((work / "research-discuss.json").read_bytes())["session"]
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
    from episteme.store import Store
    with Store(work / "store", read_only=True) as store, store.reading():
        event, = [e["payload"] for e in store.events() if e["kind"] == "pack_analysis"]
        report = json.loads(store.read(event["report"]))
    if event["pack_code_digest"] != pack_digest:
        raise ValueError("analysis was not pinned to this pack")
    verify_bundle(bundle, session, check["snapshot_hash"],
                  {event["report"], report["details"]["scores_sha256"], pack_digest})
    receipt = dict(episteme_revision=REVISION, session=session, pack=PACK, pack_sha256=pack_digest,
                   verify=check["status"], analysis=event["report"], details=report["details"],
                   outcome=report["outcome"], scientific_validity=status["scientific_validity"],
                   fixture_provider=status["fixture_provider"], export_verified=True)
    if scores:
        write(work / "receipt.json", receipt)
    elif json.loads((work / "receipt.json").read_bytes()) != receipt:
        raise ValueError("saved receipt differs from verified analysis")
    print(json.dumps(receipt, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path, nargs="?", help="scores.csv with adjacent manifest.json")
    p.add_argument("--work", type=Path, required=True, help="new directory or stored run with --verify")
    p.add_argument("--repo", type=Path, default=HERE.parents[1] / "EpistemeOS")
    p.add_argument("--verify", action="store_true", help="verify an existing run without new analysis")
    args = p.parse_args()
    if bool(args.scores) == args.verify:
        p.error("specify either scores.csv to start a new run or --verify for an existing run")
    if not args.verify:
        args.work.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=args.work, prefix="kernel-") as temp:
        digest = register(args.repo, temp)
        audit(args.work, args.scores, digest)


if __name__ == "__main__":
    main()
