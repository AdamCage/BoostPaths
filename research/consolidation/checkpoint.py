"""Atomic progress record for the single consolidation run, safe across sessions."""
import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from .inventory import BASE, HERE, OUT, ROOT


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def replace(p, text):
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    tmp.replace(p)


def checkpoint(phase=None, note=None, command=None):
    state = HERE/"state.json"
    d = json.loads(state.read_text(encoding="utf-8")) if state.exists() else dict(
        base=BASE, initial_head=BASE, initial_branch="main", initial_tag="v0.95.0",
        excluded_changes=[".gitattributes","research/branch253", "results/253",
                          "src/boostpaths/branch_paths", "tests/test_branch*253.py", "tmp/"],
        run="c01", experiment=266, publication="pending", history=[], locked={},
        resources={"cpu":"i7-14700KF", "physical":20, "logical":28, "ram_mib":65384,
                   "free_mib":44770, "free_disk_bytes":89702633472},
        queue=["audit","adapters","pilot","D","port","ablations","S","wheel","H","verify","release"],
        limits=["253 вне Git, материалы пользователя исключены из публикации",
                "локальные хеши не доказывают независимую регистрацию"],
        failures=[], expenses={}, next_command="python -m research.consolidation.inventory")
    if phase:
        d["phase"]=phase
    if note:
        d["history"].append([datetime.now(timezone.utc).isoformat(timespec="seconds"), note])
    if command:
        d["next_command"]=command
    d["reviews"]={}
    for path in sorted((HERE/"reviews").glob("*.jsonl")):
        try:
            rows = [json.loads(x) for x in path.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
            d["reviews"][path.stem]=dict(count=len(rows),reviewed=sum(r.get("status")=="reviewed" for r in rows),
                                         sha256=digest(path))
        except ValueError:
            d["reviews"][path.stem]={"pending":True}
    d["inventory"]={p.name:digest(p) for p in (OUT/x for x in
        ("inventory.jsonl","releases.tsv","tree.csv","changes.csv","history.csv")) if p.exists()}
    task=ROOT/"outputs/consolidation/c01/task.txt"
    if task.exists():
        d["task_hash"]=digest(task)
    replace(state, json.dumps(d,ensure_ascii=False,indent=2)+"\n")
    status=["# Консолидация 001–265", "",f"Этап **{d['phase']}**. Запуск c01. Срез и исходный HEAD {BASE}.",
            "", "Сначала прочесть state.json, манифесты и локальное ТЗ outputs/consolidation/c01/task.txt.",
            "Не перезаписывать замороженные решения. Не включать изменения из excluded_changes.", "",
            "Очередь " + " → ".join(d["queue"]), "", "Следующая команда","","~~~powershell",d["next_command"],"~~~",
            "", "## Сохранённые карточки", ""]
    for k,v in d["reviews"].items():
        status.append(f"- {k} — {v.get('count','…')}, reviewed {v.get('reviewed','…')}")
    status+=["","## Ограничения",""]+["- "+s for s in d["limits"]+d["failures"]]
    status+=["","## Хронология",""]+[f"- {t} {s}" for t,s in d["history"]]
    replace(HERE/"STATUS.md","\n".join(status)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ["phase","note","command"]:
        p.add_argument("--"+key)
    checkpoint(**vars(p.parse_args()))
