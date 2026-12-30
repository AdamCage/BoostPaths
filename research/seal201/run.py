"""201. Freeze the exact candidate and inference design independently of the data list."""
import json
from pathlib import Path
import sys
from research.lock193 import run as old
from boostpaths.aligned_routes import AlignedRouteBoost

source = old.source
OUT = Path("results/201")
SEEDS = (203011,203014)
GROUPS = ("markets","measure","catalog")
LIBS = tuple(old.old.LIBS)
CAP = 768


def candidate(seed,cap=CAP):
    return AlignedRouteBoost(n_estimators=cap,random_state=seed,alignment="refine")


def signature():
    cfg = old.verify()
    files = ("research/seal201/run.py","research/seal201/plan.md","research/cpu202/plan.md",
             "results/193/protocol.json","results/200/manifest.json","env/regularization/uv.lock",
             "research/real200/run.py","research/wide194/run.py","research/native196/run.py",
             "research/routes167/run.py","research/anchor175/run.py","research/holdout100/bench.py",
             "research/suite169/run.py","research/joint115/run.py",
             *(str(p.as_posix()) for p in sorted(Path("src/boostpaths").glob("*.py"))))
    return dict(order=list(GROUPS),seeds=list(SEEDS),libraries=list(LIBS),max_trials=512,
                candidate=candidate(0).get_params(),env=cfg["env"],patience=cfg["patience"],
                threshold=.03,alpha=.05,files={p:source.hash_file(p) for p in files})


def verify():
    cfg = signature()
    if cfg!=json.loads((OUT/"protocol.json").read_bytes()):
        raise ValueError("201 candidate or benchmark design changed")
    return cfg


if __name__=="__main__":
    if sys.argv[1:]==["--freeze"]:
        OUT.mkdir(exist_ok=True,parents=True)
        with (OUT/"protocol.json").open("xb") as f:
            f.write(source.encode(signature()))
    print("201 verified",verify()["candidate"])
