"""Refresh progress from receipts, never from test outcomes."""
from collections import Counter
import json
from pathlib import Path
import shutil
from .checkpoint import checkpoint,digest,replace
from .inventory import OUT,HERE,ROOT


def progress(note=None):
    state=HERE/"state.json"
    d=json.loads(state.read_bytes())
    queue=["D","port","ablations","S","wheel","H","verify","release"]
    if d["phase"] in queue:
        d["queue"]=queue[queue.index(d["phase"]):]
    locks={str(p.relative_to(ROOT).as_posix()):digest(p) for p in [
        HERE/"decision_rule.yaml",HERE/"candidates.json",HERE/"PROTOCOL.md",HERE/"panels.json",
        *OUT.glob("*.freeze.json"),*[OUT/(p+".json") for p in "DSH"],*OUT.glob("*_plan.json"),*OUT.glob("*_manifest.json"),
        *OUT.glob("*.predictions.json"),*OUT.glob("*/C.json"),OUT/"D/U.json",*OUT.glob("*/decision.json"),
        *OUT.glob("*.protocol.json"),OUT/"H_sources.json",*OUT.glob("*.parity.json"),OUT/"wheel.json",
        *OUT.glob("*.locks.jsonl"),OUT/"H.custody.json"] if p.exists()}
    for k,value in locks.items():
        if d["locked"].setdefault(k,value)!=value:
            raise ValueError(f"Changed registered decision {k}")
    local=ROOT/"outputs/consolidation/c01"
    d["workflows"]={
        "D":{"initial_pid":27336,"log":"D_full","continue":"engine D full --workers 12",
             "after":["engine D close","score D"]},
        "factorial":{"initial_pid":33464,"log":"factorial/full","continue":"factorial run --workers 4",
                     "after":["factorial verify","score D --diagnostic factorial","factorial_stats"]},
        "trajectory":{"after":["trajectory verify","score D --diagnostic trajectory"]},
        "interactions":{"after":["interactions verify","score D --diagnostic interactions"]}}
    d["command_prefix"]="env/regularization/.venv/Scripts/python -B -X utf8 -u -m research.consolidation."
    d["local"]="outputs/consolidation/c01"
    d["completed"]=["snapshot","inventory","registry","pilot","smoke/restart","D.freeze"]
    locked=[]
    for f in (local/"roles2/jobs/D").glob("*/lock.json"):
        row=json.loads(f.read_bytes())
        locked.append(row)
    statuses=Counter(a["status"] for r in locked for a in r["attempts"])
    roots=list((local/"roles2/jobs/D").glob("*/receipt.json"))
    d["expenses"].update(D_locked=len(locked),D_predicted=len(roots),D_expected=len(json.loads(
        (OUT/"D.freeze.json").read_bytes())["jobs"]),D_attempts=dict(statuses),
        D_completed_cpu_s=sum(r["attempts"][-1]["cumulative"] for r in locked),disk_free=shutil.disk_usage(ROOT).free)
    for name in ("factorial","trajectory","interactions","tree_controls","field_refit","cohort_controls",
                 "maxbias_control","catboost_guard"):
        d["workflows"].setdefault(name,{"after":[name+" verify","score D --diagnostic "+name]})
        if (OUT/f"{name}_manifest.json").exists():
            d["completed"].append(name+".predictions")
        if (OUT/name/"pairs.csv").exists():
            d["completed"].append(name+".statistics")
    for panel in "SH":
        prefix="finalists S" if panel=="S" else "distribution external"
        d["workflows"][panel]=dict(**{"continue":prefix+" full --workers 3"},
            after=[prefix+" close","score "+panel,prefix+" decide"])
        jobs=local/"roles2"/"jobs"/panel
        if jobs.exists():
            done=list(jobs.glob("*/receipt.json"))
            d["expenses"][panel+"_predicted"]=len(done)
            d["expenses"][panel+"_search_cpu_s"]=sum(json.loads((p.parent/"lock.json").read_bytes())[
                "attempts"][-1]["cumulative"] for p in done)
    for path in ["D.predictions.json","D/C.json","C.parity.csv","D/U.json","U.parity.csv",
                 "S/decision.json","wheel.json","installed.json","H.custody.json","H/decision.json",
                 "smoke_e2e.json","REPORT.html","historic_tests.csv"]:
        if (OUT/path).exists():
            d["completed"].append(path)
    replace(state,json.dumps(d,ensure_ascii=False,indent=2)+"\n")
    checkpoint(note=note)
    print(d["expenses"])


if __name__=="__main__":
    import sys
    progress(" ".join(sys.argv[1:]) or None)
