"""Audit pytest node IDs. Reconcile all opt-in reruns with the initial collection."""
from pathlib import Path
import re
from .engine import OUT, LOCAL, atomic
from .score import csv_blob


def test_record():
    home=LOCAL.parent
    def log(name):
        return (home/(name+".log")).read_text(encoding="utf-8").splitlines()
    initial=log("historical_tests")
    names=[s for s in log("historical_collect") if s.startswith("tests/")]
    states="".join(s.split()[0] for s in initial if re.match(r"^[.s]+ ",s))
    if len(names)!=len(states) or len(names)!=len(set(names)):
        raise ValueError("Incomplete initial collection")
    rows={n:dict(node=n,first="passed" if state=="." else "skipped",batch="historical_tests",status="passed")
          for n,state in zip(names,states,strict=True)}
    audit=["historical_tests "+initial[-1]]
    for name in ("arrow","lgb-path","trace-lgb","optins","cache_checks"):
        ids=(home/(name+".txt")).read_text(encoding="utf-8-sig").splitlines()
        result=log(name)[-1].strip("= ")
        if not result.startswith(f"{len(ids)} passed") or "skipped" in result or "failed" in result:
            raise ValueError("Not every opt-in test passed")
        for node in ids:
            if rows[node]["first"]!="skipped" or rows[node]["batch"]!="historical_tests":
                raise ValueError("Repeated opt-in check")
            rows[node]["batch"]=name
        audit.append(name+" "+result)
    if any(v["first"]=="skipped" and v["batch"]=="historical_tests" for v in rows.values()):
        raise ValueError("Missing opt-in test")
    atomic(OUT/"historic_tests.csv",csv_blob(list(rows.values())))
    atomic(OUT/"historic_tests.log",("\n".join(audit+[""]+log("skips"))+"\n").encode())
    print(*audit,sep="\n")


if __name__=="__main__":
    test_record()
